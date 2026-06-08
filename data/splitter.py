"""Create and verify deterministic train/validation/test splits.

SciQ already ships with official splits, so the default behavior is to preserve
those boundaries, copy them into a final split directory, and write a manifest.
For future datasets, this module can also split one JSONL file with a fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from data.loader import DEFAULT_SPLITS


@dataclass(frozen=True)
class SplitterConfig:
    """Configuration for deterministic dataset splitting."""

    seed: int = 42
    train_fraction: float = 0.8
    validation_fraction: float = 0.1
    test_fraction: float = 0.1
    fail_on_overlap: bool = True
    fail_on_within_split_duplicates: bool = True


@dataclass(frozen=True)
class SplitStats:
    """Sanity-check statistics for one output split."""

    split: str
    num_records: int
    duplicate_question_count: int
    records_with_context: int
    average_input_chars: float
    average_output_chars: float


@dataclass(frozen=True)
class SplitManifest:
    """Serializable record of how final splits were produced."""

    mode: str
    seed: int
    source: str
    output_dir: str
    split_stats: dict[str, SplitStats]
    cross_split_question_overlaps: dict[str, int]
    input_files: dict[str, str] = field(default_factory=dict)
    output_files: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly representation."""

        return asdict(self)


def split_dataset_from_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    config: SplitterConfig | None = None,
    single_file: str | Path | None = None,
) -> SplitManifest:
    """Create final split files from existing split files or one JSONL file."""

    active_config = config or SplitterConfig()
    _validate_fractions(active_config)
    input_path = Path(input_dir)
    output_path = Path(output_dir)

    if single_file is None:
        split_records, input_files = load_existing_split_files(input_path)
        mode = "preserve_existing_splits"
    else:
        source_path = Path(single_file)
        if not source_path.is_absolute():
            source_path = input_path / source_path
        records = read_jsonl(source_path)
        split_records = deterministic_split(records, config=active_config)
        input_files = {"all": str(source_path)}
        mode = "deterministic_single_file_split"

    validation_report = validate_split_records(split_records, config=active_config)
    output_files = save_split_records(split_records, output_path)

    manifest = SplitManifest(
        mode=mode,
        seed=active_config.seed,
        source=str(input_path),
        output_dir=str(output_path),
        split_stats={
            split_name: summarize_split_records(split_name, records)
            for split_name, records in split_records.items()
        },
        cross_split_question_overlaps=validation_report["cross_split_question_overlaps"],
        input_files=input_files,
        output_files=output_files,
    )
    save_manifest(manifest, output_path / "split_manifest.json")
    return manifest


def load_existing_split_files(input_dir: str | Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Load train/validation/test JSONL files that already exist."""

    input_path = Path(input_dir)
    split_records: dict[str, list[dict[str, Any]]] = {}
    input_files: dict[str, str] = {}

    for split_name in DEFAULT_SPLITS:
        split_path = input_path / f"{split_name}.jsonl"
        if split_path.exists():
            split_records[split_name] = read_jsonl(split_path)
            input_files[split_name] = str(split_path)

    if not split_records:
        raise FileNotFoundError(
            f"No split JSONL files found in {input_path}. Expected train.jsonl, "
            "validation.jsonl, and/or test.jsonl."
        )

    return split_records, input_files


def deterministic_split(
    records: Sequence[Mapping[str, Any]],
    *,
    config: SplitterConfig | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Shuffle records with a fixed seed and assign train/validation/test."""

    active_config = config or SplitterConfig()
    _validate_fractions(active_config)
    shuffled_records = [dict(record) for record in records]
    rng = random.Random(active_config.seed)
    rng.shuffle(shuffled_records)

    total_records = len(shuffled_records)
    train_end = int(total_records * active_config.train_fraction)
    validation_end = train_end + int(total_records * active_config.validation_fraction)

    split_records = {
        "train": shuffled_records[:train_end],
        "validation": shuffled_records[train_end:validation_end],
        "test": shuffled_records[validation_end:],
    }

    return {
        split_name: _stamp_split(records_for_split, split_name)
        for split_name, records_for_split in split_records.items()
    }


def validate_split_records(
    split_records: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    config: SplitterConfig | None = None,
) -> dict[str, Any]:
    """Validate that split boundaries do not leak repeated questions."""

    active_config = config or SplitterConfig()
    within_split_duplicates = {
        split_name: count_within_split_duplicate_questions(records)
        for split_name, records in split_records.items()
    }
    cross_split_overlaps = find_cross_split_question_overlaps(split_records)

    if active_config.fail_on_within_split_duplicates:
        bad_splits = {
            split_name: duplicate_count
            for split_name, duplicate_count in within_split_duplicates.items()
            if duplicate_count > 0
        }
        if bad_splits:
            raise ValueError(f"Duplicate questions found within splits: {bad_splits}")

    if active_config.fail_on_overlap:
        bad_overlaps = {
            split_pair: overlap_count
            for split_pair, overlap_count in cross_split_overlaps.items()
            if overlap_count > 0
        }
        if bad_overlaps:
            raise ValueError(f"Question leakage found across splits: {bad_overlaps}")

    return {
        "within_split_duplicate_questions": within_split_duplicates,
        "cross_split_question_overlaps": cross_split_overlaps,
    }


def find_cross_split_question_overlaps(
    split_records: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, int]:
    """Count normalized question overlaps between every split pair."""

    question_sets = {
        split_name: {
            question
            for question in (extract_normalized_question(record) for record in records)
            if question
        }
        for split_name, records in split_records.items()
    }

    overlaps: dict[str, int] = {}
    split_names = list(question_sets)
    for left_index, left_split in enumerate(split_names):
        for right_split in split_names[left_index + 1 :]:
            overlap_key = f"{left_split}__{right_split}"
            overlaps[overlap_key] = len(question_sets[left_split] & question_sets[right_split])

    return overlaps


def count_within_split_duplicate_questions(records: Sequence[Mapping[str, Any]]) -> int:
    """Count repeated normalized questions within one split."""

    seen_questions: set[str] = set()
    duplicate_count = 0

    for record in records:
        question = extract_normalized_question(record)
        if not question:
            continue
        if question in seen_questions:
            duplicate_count += 1
        seen_questions.add(question)

    return duplicate_count


def extract_normalized_question(record: Mapping[str, Any]) -> str:
    """Extract a comparable question string from raw, Alpaca, or ChatML records."""

    if "question" in record:
        return _normalize_for_matching(record["question"])

    if "input" in record:
        return _normalize_for_matching(_extract_question_from_prompt(record["input"]))

    if "messages" in record:
        user_messages = [
            message.get("content", "")
            for message in record["messages"]
            if message.get("role") == "user"
        ]
        return _normalize_for_matching(_extract_question_from_prompt(user_messages[-1] if user_messages else ""))

    return ""


def summarize_split_records(
    split_name: str,
    records: Sequence[Mapping[str, Any]],
) -> SplitStats:
    """Compute compact split statistics for the manifest."""

    input_lengths: list[int] = []
    output_lengths: list[int] = []
    records_with_context = 0

    for record in records:
        input_text, output_text = extract_input_output_text(record)
        input_lengths.append(len(input_text))
        output_lengths.append(len(output_text))
        if "Context:\n" in input_text:
            records_with_context += 1

    return SplitStats(
        split=split_name,
        num_records=len(records),
        duplicate_question_count=count_within_split_duplicate_questions(records),
        records_with_context=records_with_context,
        average_input_chars=_safe_average(sum(input_lengths), len(input_lengths)),
        average_output_chars=_safe_average(sum(output_lengths), len(output_lengths)),
    )


def extract_input_output_text(record: Mapping[str, Any]) -> tuple[str, str]:
    """Return input/output text from supported record schemas."""

    if "input" in record and "output" in record:
        return _clean_text(record["input"]), _clean_text(record["output"])

    if "messages" in record:
        user_text = ""
        assistant_text = ""
        for message in record["messages"]:
            if message.get("role") == "user":
                user_text = _clean_text(message.get("content"))
            elif message.get("role") == "assistant":
                assistant_text = _clean_text(message.get("content"))
        return user_text, assistant_text

    return _clean_text(record.get("question")), _clean_text(record.get("correct_answer"))


def save_split_records(
    split_records: Mapping[str, Sequence[Mapping[str, Any]]],
    output_dir: str | Path,
) -> dict[str, str]:
    """Write final split JSONL files."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    output_files: dict[str, str] = {}

    for split_name, records in split_records.items():
        split_path = output_path / f"{split_name}.jsonl"
        write_jsonl(split_path, records)
        output_files[split_name] = str(split_path)

    return output_files


def save_manifest(manifest: SplitManifest, output_path: str | Path) -> Path:
    """Write a split manifest as pretty JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True) + "\n")
    return path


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
    """Create the command-line interface for final split generation."""

    parser = argparse.ArgumentParser(description="Create final deterministic SFT splits.")
    parser.add_argument("--input-dir", type=Path, default=Path("artifacts/data/sft_alpaca"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data/sft_final"))
    parser.add_argument("--single-file", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--allow-overlap", action="store_true")
    parser.add_argument("--allow-within-split-duplicates", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run final split creation and validation from the command line."""

    args = build_arg_parser().parse_args(argv)
    config = SplitterConfig(
        seed=args.seed,
        train_fraction=args.train_fraction,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        fail_on_overlap=not args.allow_overlap,
        fail_on_within_split_duplicates=not args.allow_within_split_duplicates,
    )
    manifest = split_dataset_from_dir(
        args.input_dir,
        args.output_dir,
        config=config,
        single_file=args.single_file,
    )

    for split_name, stats in manifest.split_stats.items():
        print(
            f"{split_name}: {stats.num_records} records; "
            f"duplicates={stats.duplicate_question_count}; "
            f"context rows={stats.records_with_context}"
        )
    print(f"Cross-split overlaps: {manifest.cross_split_question_overlaps}")
    print(f"Wrote final split artifacts to {args.output_dir}")
    return 0


def _stamp_split(
    records: Sequence[Mapping[str, Any]],
    split_name: str,
) -> list[dict[str, Any]]:
    """Return records with metadata split labels updated after resplitting."""

    stamped_records: list[dict[str, Any]] = []
    for record in records:
        stamped_record = dict(record)
        stamped_record["split"] = split_name
        if isinstance(stamped_record.get("metadata"), dict):
            # Keep metadata consistent for later training/evaluation audit trails.
            stamped_record["metadata"] = {**stamped_record["metadata"], "split": split_name}
        stamped_records.append(stamped_record)
    return stamped_records


def _extract_question_from_prompt(prompt: Any) -> str:
    """Extract the text after the final `Question:` marker when present."""

    prompt_text = _clean_text(prompt)
    match = re.search(r"Question:\s*(.+)\s*$", prompt_text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return prompt_text


def _validate_fractions(config: SplitterConfig) -> None:
    """Ensure split fractions form a valid partition."""

    fractions = [config.train_fraction, config.validation_fraction, config.test_fraction]
    if any(fraction < 0 for fraction in fractions):
        raise ValueError("Split fractions must be non-negative")
    if not 0.999 <= sum(fractions) <= 1.001:
        raise ValueError(
            "Split fractions must sum to 1.0; got "
            f"{config.train_fraction + config.validation_fraction + config.test_fraction:.4f}"
        )


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for leakage checks."""

    cleaned_text = _clean_text(value).lower()
    return re.sub(r"\s+", " ", cleaned_text)


def _safe_average(total: int, count: int) -> float:
    """Avoid division by zero for empty splits."""

    if count == 0:
        return 0.0
    return round(total / count, 2)


if __name__ == "__main__":
    raise SystemExit(main())
