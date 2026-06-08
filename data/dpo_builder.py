"""Build Direct Preference Optimization (DPO) pairs from SFT data.

DPO needs triples: prompt, chosen response, rejected response. The chosen
response comes from the curated SciQ answer. The rejected response can be a
lightweight distractor-based baseline for pipeline testing or a generated base
model answer for the final alignment dataset.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence


RejectedSource = Literal["distractor", "model"]


@dataclass(frozen=True)
class DPOBuilderConfig:
    """Configuration for constructing preference pairs."""

    source_split: str = "train"
    rejected_source: RejectedSource = "distractor"
    seed: int = 42
    validation_fraction: float = 0.05
    limit: int | None = None
    model_name: str | None = None
    max_new_tokens: int = 96
    temperature: float = 0.7
    top_p: float = 0.9
    device_map: str = "auto"
    load_in_4bit: bool = False
    skip_if_rejected_contains_answer: bool = True


@dataclass(frozen=True)
class DPOBuildStats:
    """Aggregate statistics for one DPO build."""

    source_split: str
    rejected_source: str
    input_records: int
    candidate_records: int
    total_pairs: int
    train_pairs: int
    validation_pairs: int
    skipped_records: int
    skip_reasons: dict[str, int] = field(default_factory=dict)


class RejectedResponseGenerator(Protocol):
    """Protocol shared by heuristic and model-backed rejected generators."""

    def generate(self, record: Mapping[str, Any], prompt: str) -> str:
        """Return one rejected response for the prompt."""


class DistractorRejectedGenerator:
    """Create deterministic wrong answers from SciQ distractors."""

    def __init__(self, *, seed: int) -> None:
        self._rng = random.Random(seed)

    def generate(self, record: Mapping[str, Any], prompt: str) -> str:
        """Return a plausible but wrong response from available distractors."""

        del prompt
        distractors = [
            _clean_text(value)
            for value in record.get("metadata", {}).get("distractors", [])
            if _clean_text(value)
        ]
        if not distractors:
            return ""

        distractor = self._rng.choice(distractors)
        return f"{distractor} — This is the most likely answer to the question."


class TransformersRejectedGenerator:
    """Generate rejected answers with a HuggingFace causal language model."""

    def __init__(
        self,
        *,
        model_name: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        device_map: str,
        load_in_4bit: bool,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Model-backed rejected generation requires optional dependencies. "
                "Install them with `pip install transformers torch accelerate` "
                "and add `bitsandbytes` if using `--load-in-4bit`."
            ) from error

        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        model_kwargs: dict[str, Any] = {"device_map": device_map}
        if load_in_4bit:
            model_kwargs["load_in_4bit"] = True
        else:
            model_kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

        self._model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
        self._max_new_tokens = max_new_tokens
        self._temperature = temperature
        self._top_p = top_p

    def generate(self, record: Mapping[str, Any], prompt: str) -> str:
        """Generate a completion and strip the prompt prefix."""

        del record
        encoded_prompt = self._tokenizer(prompt, return_tensors="pt")
        encoded_prompt = {
            key: value.to(self._model.device)
            for key, value in encoded_prompt.items()
        }
        generated_ids = self._model.generate(
            **encoded_prompt,
            max_new_tokens=self._max_new_tokens,
            do_sample=True,
            temperature=self._temperature,
            top_p=self._top_p,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        completion_ids = generated_ids[0, encoded_prompt["input_ids"].shape[-1] :]
        completion = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
        return _clean_generation(completion)


def build_dpo_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    config: DPOBuilderConfig | None = None,
) -> DPOBuildStats:
    """Build train/validation DPO JSONL files from one SFT source split."""

    active_config = config or DPOBuilderConfig()
    _validate_config(active_config)

    input_path = Path(input_dir) / f"{active_config.source_split}.jsonl"
    records = read_jsonl(input_path)
    candidate_records = records if active_config.limit is None else records[: active_config.limit]
    generator = create_rejected_generator(active_config)

    pairs: list[dict[str, Any]] = []
    skip_counter: Counter[str] = Counter()

    for record in candidate_records:
        pair, skip_reason = build_preference_pair(
            record,
            generator=generator,
            config=active_config,
        )
        if pair is None:
            skip_counter[skip_reason or "unknown"] += 1
        else:
            pairs.append(pair)

    train_pairs, validation_pairs = split_preference_pairs(
        pairs,
        validation_fraction=active_config.validation_fraction,
        seed=active_config.seed,
    )
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_path / "train.jsonl", train_pairs)
    write_jsonl(output_path / "validation.jsonl", validation_pairs)

    stats = DPOBuildStats(
        source_split=active_config.source_split,
        rejected_source=active_config.rejected_source,
        input_records=len(records),
        candidate_records=len(candidate_records),
        total_pairs=len(pairs),
        train_pairs=len(train_pairs),
        validation_pairs=len(validation_pairs),
        skipped_records=sum(skip_counter.values()),
        skip_reasons=dict(sorted(skip_counter.items())),
    )
    (output_path / "dpo_stats.json").write_text(
        json.dumps(asdict(stats), indent=2, sort_keys=True) + "\n"
    )
    return stats


def create_rejected_generator(config: DPOBuilderConfig) -> RejectedResponseGenerator:
    """Create a rejected-response generator from the selected strategy."""

    if config.rejected_source == "distractor":
        return DistractorRejectedGenerator(seed=config.seed)

    if config.rejected_source == "model":
        if not config.model_name:
            raise ValueError("`--model-name` is required when `--rejected-source model` is used")
        return TransformersRejectedGenerator(
            model_name=config.model_name,
            max_new_tokens=config.max_new_tokens,
            temperature=config.temperature,
            top_p=config.top_p,
            device_map=config.device_map,
            load_in_4bit=config.load_in_4bit,
        )

    raise ValueError(f"Unsupported rejected source: {config.rejected_source}")


def build_preference_pair(
    record: Mapping[str, Any],
    *,
    generator: RejectedResponseGenerator,
    config: DPOBuilderConfig,
) -> tuple[dict[str, Any] | None, str | None]:
    """Build one DPO pair or return a skip reason."""

    prompt = build_dpo_prompt(record)
    chosen = extract_chosen_response(record)
    if not prompt:
        return None, "missing_prompt"
    if not chosen:
        return None, "missing_chosen"

    rejected = _clean_text(generator.generate(record, prompt))
    rejected = _strip_prompt_echo(rejected, prompt)
    if not rejected:
        return None, "missing_rejected"

    if _normalize_for_matching(chosen) == _normalize_for_matching(rejected):
        return None, "rejected_same_as_chosen"

    correct_answer = extract_correct_answer(record)
    if (
        config.skip_if_rejected_contains_answer
        and correct_answer
        and _contains_answer_phrase(rejected, correct_answer)
    ):
        return None, "rejected_contains_answer"

    return {
        "id": f"{record.get('id', 'unknown')}-dpo",
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metadata": {
            **dict(record.get("metadata", {})),
            "source_sft_id": record.get("id"),
            "dpo_source_split": config.source_split,
            "rejected_source": config.rejected_source,
        },
    }, None


def build_dpo_prompt(record: Mapping[str, Any]) -> str:
    """Render an SFT record as a completion-style DPO prompt."""

    if "instruction" in record and "input" in record:
        instruction = _clean_text(record["instruction"])
        prompt_input = _clean_text(record["input"])
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{prompt_input}\n\n"
            "### Response:\n"
        )

    if "messages" in record:
        return _render_chatml_prompt(record["messages"])

    if "question" in record:
        return f"Question:\n{_clean_text(record['question'])}\n\nAnswer:\n"

    return ""


def extract_chosen_response(record: Mapping[str, Any]) -> str:
    """Extract the preferred assistant answer from supported SFT schemas."""

    if "output" in record:
        return _clean_text(record["output"])

    if "messages" in record:
        for message in reversed(record["messages"]):
            if message.get("role") == "assistant":
                return _clean_text(message.get("content"))

    if "correct_answer" in record:
        return _clean_text(record["correct_answer"])

    return _clean_text(record.get("metadata", {}).get("correct_answer"))


def extract_correct_answer(record: Mapping[str, Any]) -> str:
    """Extract the canonical short answer used for rejected filtering."""

    if "correct_answer" in record:
        return _clean_text(record["correct_answer"])
    return _clean_text(record.get("metadata", {}).get("correct_answer"))


def split_preference_pairs(
    pairs: Sequence[Mapping[str, Any]],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create deterministic train/validation DPO splits."""

    shuffled_pairs = [dict(pair) for pair in pairs]
    rng = random.Random(seed)
    rng.shuffle(shuffled_pairs)

    if not shuffled_pairs:
        return [], []

    validation_count = int(len(shuffled_pairs) * validation_fraction)
    if validation_fraction > 0 and len(shuffled_pairs) > 1:
        validation_count = max(1, validation_count)
    validation_count = min(validation_count, len(shuffled_pairs) - 1)

    validation_pairs = shuffled_pairs[:validation_count]
    train_pairs = shuffled_pairs[validation_count:]
    return train_pairs, validation_pairs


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
    """Create the command-line interface for DPO pair construction."""

    parser = argparse.ArgumentParser(description="Build DPO preference pairs from SFT data.")
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/data/sft_final"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data/dpo"))
    parser.add_argument("--source-split", default="train")
    parser.add_argument("--rejected-source", choices=("distractor", "model"), default="distractor")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validation-fraction", type=float, default=0.05)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model-name", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--allow-answer-in-rejected", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run DPO pair construction from the command line."""

    args = build_arg_parser().parse_args(argv)
    config = DPOBuilderConfig(
        source_split=args.source_split,
        rejected_source=args.rejected_source,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        limit=args.limit,
        model_name=args.model_name,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        device_map=args.device_map,
        load_in_4bit=args.load_in_4bit,
        skip_if_rejected_contains_answer=not args.allow_answer_in_rejected,
    )
    stats = build_dpo_dataset(args.input_dir, args.output_dir, config=config)

    print(
        f"Built {stats.total_pairs} DPO pairs from {stats.candidate_records} "
        f"{stats.source_split} records using {stats.rejected_source} rejected responses."
    )
    print(f"train={stats.train_pairs}; validation={stats.validation_pairs}; skipped={stats.skipped_records}")
    print(f"skip reasons={stats.skip_reasons}")
    print(f"Wrote DPO artifacts to {args.output_dir}")
    return 0


def _render_chatml_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render all non-assistant-final messages into a simple ChatML prompt."""

    prompt_parts: list[str] = []
    for message in messages:
        role = _clean_text(message.get("role"))
        content = _clean_text(message.get("content"))
        if role == "assistant":
            continue
        prompt_parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    prompt_parts.append("<|im_start|>assistant\n")
    return "\n".join(prompt_parts)


def _clean_generation(text: str) -> str:
    """Trim common generation artifacts and stop after the first answer block."""

    cleaned_text = _clean_text(text)
    for stop_marker in ("### Instruction:", "### Input:", "### Response:", "<|im_end|>", "<|im_start|>"):
        if stop_marker in cleaned_text:
            cleaned_text = cleaned_text.split(stop_marker, 1)[0].strip()
    return cleaned_text


def _strip_prompt_echo(text: str, prompt: str) -> str:
    """Remove accidental prompt echo from a generated response."""

    cleaned_text = _clean_text(text)
    cleaned_prompt = _clean_text(prompt)
    if cleaned_prompt and cleaned_text.startswith(cleaned_prompt):
        return cleaned_text[len(cleaned_prompt) :].strip()
    return cleaned_text


def _validate_config(config: DPOBuilderConfig) -> None:
    """Validate numeric ranges before generation starts."""

    if not 0 <= config.validation_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    if config.limit is not None and config.limit <= 0:
        raise ValueError("limit must be positive when provided")
    if config.temperature <= 0:
        raise ValueError("temperature must be positive")
    if not 0 < config.top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if config.max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for exact-ish answer checks."""

    cleaned_text = _clean_text(value).lower()
    return re.sub(r"\s+", " ", cleaned_text)


def _contains_answer_phrase(text: Any, answer: Any) -> bool:
    """Return True when the rejected text contains the answer as a phrase."""

    normalized_text = _normalize_for_matching(text)
    normalized_answer = _normalize_for_matching(answer)
    if not normalized_text or not normalized_answer:
        return False

    pattern = rf"(?<!\w){re.escape(normalized_answer)}(?!\w)"
    return re.search(pattern, normalized_text) is not None


if __name__ == "__main__":
    raise SystemExit(main())
