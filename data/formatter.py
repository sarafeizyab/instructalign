"""Format filtered SciQ records into instruction-tuning examples.

The formatter is the bridge between a clean QA dataset and supervised
fine-tuning (SFT). It preserves raw provenance in metadata while presenting the
model with a stable prompt/response contract.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from data.loader import DEFAULT_SPLITS


TemplateName = Literal["alpaca", "chatml"]
AnswerStyle = Literal["answer_only", "concise_explanation"]

DEFAULT_SYSTEM_PROMPT = (
    "You are a scientific question-answering assistant. Answer accurately, "
    "concisely, and only with information supported by the provided context "
    "or standard science knowledge."
)
DEFAULT_INSTRUCTION = (
    "Answer the science question using the provided context when available."
)
REQUIRED_FILTERED_FIELDS = ("id", "split", "source_index", "question", "correct_answer", "support")


@dataclass(frozen=True)
class FormatterConfig:
    """Configuration for converting filtered raw records into SFT examples."""

    template: TemplateName = "alpaca"
    answer_style: AnswerStyle = "concise_explanation"
    instruction: str = DEFAULT_INSTRUCTION
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    include_context: bool = True
    max_context_chars: int = 1_200
    max_explanation_chars: int = 280


@dataclass(frozen=True)
class FormatStats:
    """Aggregate statistics for one formatted split."""

    split: str
    input_records: int
    formatted_records: int
    records_with_context: int
    average_input_chars: float
    average_output_chars: float
    template: str
    answer_style: str


def format_dataset_from_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    config: FormatterConfig | None = None,
    split_names: Sequence[str] = DEFAULT_SPLITS,
) -> dict[str, FormatStats]:
    """Format every available split from filtered JSONL files."""

    active_config = config or FormatterConfig()
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    stats_by_split: dict[str, FormatStats] = {}

    for split_name in split_names:
        split_input_path = input_path / f"{split_name}.jsonl"
        if not split_input_path.exists():
            continue

        raw_records = read_jsonl(split_input_path)
        formatted_records = [
            format_record(record, config=active_config)
            for record in raw_records
        ]
        split_output_path = output_path / f"{split_name}.jsonl"
        write_jsonl(split_output_path, formatted_records)

        stats_by_split[split_name] = summarize_formatted_split(
            split_name,
            formatted_records,
            config=active_config,
            input_records=len(raw_records),
        )

    stats_path = output_path / "format_stats.json"
    stats_payload = {
        split_name: asdict(stats)
        for split_name, stats in stats_by_split.items()
    }
    stats_path.write_text(json.dumps(stats_payload, indent=2, sort_keys=True) + "\n")
    return stats_by_split


def format_record(
    record: Mapping[str, Any],
    *,
    config: FormatterConfig | None = None,
) -> dict[str, Any]:
    """Format one filtered SciQ record as Alpaca or ChatML."""

    active_config = config or FormatterConfig()
    validate_filtered_record(record)

    prompt_input = build_prompt_input(record, config=active_config)
    output = build_output(record, config=active_config)
    metadata = build_metadata(record)

    if active_config.template == "alpaca":
        return {
            "id": record["id"],
            "instruction": active_config.instruction,
            "input": prompt_input,
            "output": output,
            "metadata": metadata,
        }

    if active_config.template == "chatml":
        return {
            "id": record["id"],
            "messages": [
                {"role": "system", "content": active_config.system_prompt},
                {"role": "user", "content": prompt_input},
                {"role": "assistant", "content": output},
            ],
            "metadata": metadata,
        }

    raise ValueError(f"Unsupported template: {active_config.template}")


def validate_filtered_record(record: Mapping[str, Any]) -> None:
    """Fail early if the filtered artifact is missing required fields."""

    missing_fields = sorted(set(REQUIRED_FILTERED_FIELDS) - set(record))
    if missing_fields:
        joined_fields = ", ".join(missing_fields)
        raise ValueError(f"Filtered record is missing required fields: {joined_fields}")

    if not _clean_text(record["question"]):
        raise ValueError(f"Record {record.get('id', '<unknown>')} has an empty question")
    if not _clean_text(record["correct_answer"]):
        raise ValueError(f"Record {record.get('id', '<unknown>')} has an empty answer")


def build_prompt_input(
    record: Mapping[str, Any],
    *,
    config: FormatterConfig | None = None,
) -> str:
    """Build the user-visible input field for an instruction example."""

    active_config = config or FormatterConfig()
    question = _clean_text(record["question"])
    support = _clean_text(record.get("support"))

    if active_config.include_context and support:
        context = _truncate_text(support, active_config.max_context_chars)
        return f"Context:\n{context}\n\nQuestion:\n{question}"

    return f"Question:\n{question}"


def build_output(
    record: Mapping[str, Any],
    *,
    config: FormatterConfig | None = None,
) -> str:
    """Build the target assistant response for SFT."""

    active_config = config or FormatterConfig()
    answer = _clean_text(record["correct_answer"])

    if active_config.answer_style == "answer_only":
        return answer

    support_sentence = extract_support_sentence(
        support=record.get("support", ""),
        answer=answer,
        max_chars=active_config.max_explanation_chars,
    )
    if not support_sentence:
        return answer

    if _normalize_for_matching(support_sentence) == _normalize_for_matching(answer):
        return answer

    return f"{answer} — {support_sentence}"


def extract_support_sentence(
    *,
    support: Any,
    answer: str,
    max_chars: int,
) -> str:
    """Find a concise support sentence that contains the canonical answer."""

    support_text = _clean_text(support)
    if not support_text:
        return ""

    normalized_answer = _normalize_for_matching(answer)
    for sentence in split_sentences(support_text):
        # Prefer a sentence that explicitly contains the answer string.
        if normalized_answer and normalized_answer in _normalize_for_matching(sentence):
            return _truncate_text(sentence, max_chars)

    return ""


def split_sentences(text: str) -> list[str]:
    """Split support text into simple sentence-like chunks."""

    cleaned_text = re.sub(r"\s+", " ", _clean_text(text))
    if not cleaned_text:
        return []
    return [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", cleaned_text) if sentence.strip()]


def build_metadata(record: Mapping[str, Any]) -> dict[str, Any]:
    """Keep provenance and distractors outside the prompt for later DPO/eval use."""

    return {
        "source": "sciq",
        "source_id": record["id"],
        "split": record["split"],
        "source_index": record["source_index"],
        "correct_answer": record["correct_answer"],
        "distractors": list(record.get("distractors", [])),
        "has_context": bool(_clean_text(record.get("support"))),
    }


def summarize_formatted_split(
    split_name: str,
    records: Sequence[Mapping[str, Any]],
    *,
    config: FormatterConfig,
    input_records: int,
) -> FormatStats:
    """Compute small sanity-check stats for formatted artifacts."""

    input_lengths: list[int] = []
    output_lengths: list[int] = []
    records_with_context = 0

    for record in records:
        if config.template == "alpaca":
            input_text = _clean_text(record["input"])
            output_text = _clean_text(record["output"])
        else:
            user_message = record["messages"][1]["content"]
            assistant_message = record["messages"][2]["content"]
            input_text = _clean_text(user_message)
            output_text = _clean_text(assistant_message)

        input_lengths.append(len(input_text))
        output_lengths.append(len(output_text))
        if "Context:\n" in input_text:
            records_with_context += 1

    return FormatStats(
        split=split_name,
        input_records=input_records,
        formatted_records=len(records),
        records_with_context=records_with_context,
        average_input_chars=_safe_average(sum(input_lengths), len(input_lengths)),
        average_output_chars=_safe_average(sum(output_lengths), len(output_lengths)),
        template=config.template,
        answer_style=config.answer_style,
    )


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read newline-delimited JSON records."""

    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as input_file:
        for line_number, line in enumerate(input_file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
    return records


def write_jsonl(path: str | Path, records: Sequence[Mapping[str, Any]]) -> Path:
    """Write records as newline-delimited JSON."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for SFT formatting."""

    parser = argparse.ArgumentParser(description="Format filtered SciQ records for SFT.")
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/data/filtered_raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data/sft_alpaca"))
    parser.add_argument("--template", choices=("alpaca", "chatml"), default="alpaca")
    parser.add_argument(
        "--answer-style",
        choices=("answer_only", "concise_explanation"),
        default="concise_explanation",
    )
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--max-context-chars", type=int, default=1_200)
    parser.add_argument("--max-explanation-chars", type=int, default=280)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the formatter from the command line."""

    args = build_arg_parser().parse_args(argv)
    config = FormatterConfig(
        template=args.template,
        answer_style=args.answer_style,
        include_context=not args.no_context,
        max_context_chars=args.max_context_chars,
        max_explanation_chars=args.max_explanation_chars,
    )
    stats_by_split = format_dataset_from_dir(
        args.input_dir,
        args.output_dir,
        config=config,
    )

    for split_name, stats in stats_by_split.items():
        print(
            f"{split_name}: formatted {stats.formatted_records}/{stats.input_records}; "
            f"context rows={stats.records_with_context}; "
            f"avg input chars={stats.average_input_chars}; "
            f"avg output chars={stats.average_output_chars}"
        )
    print(f"Wrote formatted SFT artifacts to {args.output_dir}")
    return 0


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for simple answer/support matching."""

    cleaned_text = _clean_text(value).lower()
    return re.sub(r"\s+", " ", cleaned_text)


def _truncate_text(text: str, max_chars: int) -> str:
    """Truncate long context without cutting through trailing whitespace."""

    cleaned_text = _clean_text(text)
    if len(cleaned_text) <= max_chars:
        return cleaned_text

    truncated = cleaned_text[:max_chars].rstrip()
    return f"{truncated}..."


def _safe_average(total: int, count: int) -> float:
    """Avoid division by zero for empty splits."""

    if count == 0:
        return 0.0
    return round(total / count, 2)


if __name__ == "__main__":
    raise SystemExit(main())
