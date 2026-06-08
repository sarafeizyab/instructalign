"""Load and inspect the raw SciQ dataset for InstructAlign.

This module is intentionally small and conservative: it downloads the raw
dataset, validates the expected schema, and produces an inspection summary.
Filtering, formatting, and splitting belong in later pipeline files.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence


DEFAULT_DATASET_NAME = "allenai/sciq"
DEFAULT_SPLITS = ("train", "validation", "test")
REQUIRED_COLUMNS = (
    "question",
    "correct_answer",
    "distractor1",
    "distractor2",
    "distractor3",
    "support",
)


@dataclass(frozen=True)
class SciQExample:
    """A typed view over one raw SciQ row."""

    question: str
    correct_answer: str
    distractors: tuple[str, str, str]
    support: str
    split: str | None = None
    source_index: int | None = None

    @classmethod
    def from_record(
        cls,
        record: Mapping[str, Any],
        *,
        split: str | None = None,
        source_index: int | None = None,
    ) -> "SciQExample":
        """Convert a raw dataset row into a normalized example."""

        missing_columns = sorted(set(REQUIRED_COLUMNS) - set(record))
        if missing_columns:
            joined_columns = ", ".join(missing_columns)
            raise ValueError(f"SciQ record is missing required columns: {joined_columns}")

        return cls(
            question=_clean_text(record["question"]),
            correct_answer=_clean_text(record["correct_answer"]),
            distractors=(
                _clean_text(record["distractor1"]),
                _clean_text(record["distractor2"]),
                _clean_text(record["distractor3"]),
            ),
            support=_clean_text(record["support"]),
            split=split,
            source_index=source_index,
        )


@dataclass(frozen=True)
class SplitSummary:
    """Inspection statistics for one dataset split."""

    name: str
    num_rows: int
    scanned_rows: int
    columns: list[str]
    missing_required_columns: list[str]
    empty_question_count: int
    empty_answer_count: int
    empty_support_count: int
    duplicate_question_count: int
    average_question_chars: float
    average_answer_chars: float
    preview: list[dict[str, Any]]


@dataclass(frozen=True)
class DatasetSummary:
    """Serializable inspection report for the raw SciQ dataset."""

    dataset_name: str
    splits: dict[str, SplitSummary]
    required_columns: list[str]
    cross_split_question_overlaps: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return asdict(self)


def load_sciq_dataset(
    dataset_name: str = DEFAULT_DATASET_NAME,
    *,
    cache_dir: str | Path | None = None,
    revision: str | None = None,
):
    """Load SciQ from HuggingFace Datasets.

    The dependency is imported lazily so tests for schema/summary logic can run
    without installing the full ML stack.
    """

    try:
        from datasets import load_dataset
    except ImportError as error:
        raise RuntimeError(
            "Missing dependency `datasets`. Install project dependencies with "
            "`pip install -r requirements.txt` before downloading SciQ."
        ) from error

    load_kwargs: dict[str, Any] = {
        "path": dataset_name,
        "trust_remote_code": False,
    }
    if cache_dir is not None:
        load_kwargs["cache_dir"] = str(cache_dir)
    if revision is not None:
        load_kwargs["revision"] = revision

    return load_dataset(**load_kwargs)


def validate_sciq_schema(dataset: Mapping[str, Any]) -> None:
    """Raise a clear error if any split is missing required SciQ columns."""

    split_errors: list[str] = []
    for split_name, split_dataset in _iter_splits(dataset):
        missing_columns = _missing_required_columns(split_dataset)
        if missing_columns:
            joined_columns = ", ".join(missing_columns)
            split_errors.append(f"{split_name}: {joined_columns}")

    if split_errors:
        joined_errors = "; ".join(split_errors)
        raise ValueError(f"SciQ schema validation failed ({joined_errors})")


def iter_examples(
    split_dataset: Any,
    *,
    split: str | None = None,
    limit: int | None = None,
) -> Iterator[SciQExample]:
    """Yield normalized SciQ examples from one split."""

    row_count = len(split_dataset)
    selected_count = row_count if limit is None else min(row_count, limit)

    for source_index in range(selected_count):
        record = _get_record(split_dataset, source_index)
        yield SciQExample.from_record(record, split=split, source_index=source_index)


def summarize_dataset(
    dataset: Mapping[str, Any],
    *,
    dataset_name: str = DEFAULT_DATASET_NAME,
    preview_rows: int = 3,
    scan_limit: int | None = None,
) -> DatasetSummary:
    """Build an inspection summary across all available splits."""

    split_summaries: dict[str, SplitSummary] = {}
    for split_name, split_dataset in _iter_splits(dataset):
        split_summaries[split_name] = summarize_split(
            split_dataset,
            split_name=split_name,
            preview_rows=preview_rows,
            scan_limit=scan_limit,
        )

    return DatasetSummary(
        dataset_name=dataset_name,
        splits=split_summaries,
        required_columns=list(REQUIRED_COLUMNS),
        cross_split_question_overlaps=find_cross_split_question_overlaps(
            dataset,
            scan_limit=scan_limit,
        ),
    )


def summarize_split(
    split_dataset: Any,
    *,
    split_name: str,
    preview_rows: int = 3,
    scan_limit: int | None = None,
) -> SplitSummary:
    """Build inspection statistics for one split."""

    row_count = len(split_dataset)
    scanned_count = row_count if scan_limit is None else min(row_count, scan_limit)
    seen_questions: set[str] = set()
    duplicate_question_count = 0
    empty_question_count = 0
    empty_answer_count = 0
    empty_support_count = 0
    total_question_chars = 0
    total_answer_chars = 0

    for source_index in range(scanned_count):
        record = _get_record(split_dataset, source_index)
        question = _clean_text(record.get("question"))
        correct_answer = _clean_text(record.get("correct_answer"))
        support = _clean_text(record.get("support"))

        if not question:
            empty_question_count += 1
        if not correct_answer:
            empty_answer_count += 1
        if not support:
            empty_support_count += 1

        normalized_question = _normalize_for_matching(question)
        if normalized_question:
            if normalized_question in seen_questions:
                duplicate_question_count += 1
            seen_questions.add(normalized_question)

        total_question_chars += len(question)
        total_answer_chars += len(correct_answer)

    preview = _build_preview(split_dataset, split_name=split_name, preview_rows=preview_rows)

    return SplitSummary(
        name=split_name,
        num_rows=row_count,
        scanned_rows=scanned_count,
        columns=_column_names(split_dataset),
        missing_required_columns=_missing_required_columns(split_dataset),
        empty_question_count=empty_question_count,
        empty_answer_count=empty_answer_count,
        empty_support_count=empty_support_count,
        duplicate_question_count=duplicate_question_count,
        average_question_chars=_safe_average(total_question_chars, scanned_count),
        average_answer_chars=_safe_average(total_answer_chars, scanned_count),
        preview=preview,
    )


def find_cross_split_question_overlaps(
    dataset: Mapping[str, Any],
    *,
    scan_limit: int | None = None,
) -> dict[str, int]:
    """Count repeated questions across splits to flag possible leakage."""

    split_questions: dict[str, set[str]] = {}
    for split_name, split_dataset in _iter_splits(dataset):
        row_count = len(split_dataset)
        scanned_count = row_count if scan_limit is None else min(row_count, scan_limit)
        questions: set[str] = set()

        for source_index in range(scanned_count):
            record = _get_record(split_dataset, source_index)
            question = _normalize_for_matching(record.get("question"))
            if question:
                questions.add(question)

        split_questions[split_name] = questions

    overlaps: dict[str, int] = {}
    split_names = list(split_questions)
    for left_index, left_split in enumerate(split_names):
        for right_split in split_names[left_index + 1 :]:
            overlap_key = f"{left_split}__{right_split}"
            overlaps[overlap_key] = len(split_questions[left_split] & split_questions[right_split])

    return overlaps


def save_summary(summary: DatasetSummary, output_path: str | Path) -> Path:
    """Write an inspection summary to disk as pretty JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary.to_dict(), indent=2, sort_keys=True) + "\n")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for quick dataset inspection."""

    parser = argparse.ArgumentParser(description="Load and inspect the raw SciQ dataset.")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--preview-rows", type=int, default=3)
    parser.add_argument("--scan-limit", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("artifacts/data/raw_sciq_summary.json"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a lightweight SciQ inspection from the command line."""

    args = build_arg_parser().parse_args(argv)
    dataset = load_sciq_dataset(
        args.dataset_name,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    validate_sciq_schema(dataset)
    summary = summarize_dataset(
        dataset,
        dataset_name=args.dataset_name,
        preview_rows=args.preview_rows,
        scan_limit=args.scan_limit,
    )
    output_path = save_summary(summary, args.output)
    print(f"Wrote SciQ inspection summary to {output_path}")
    return 0


def _iter_splits(dataset: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
    """Yield split datasets in the standard order when those names exist."""

    yielded_splits: set[str] = set()
    for split_name in DEFAULT_SPLITS:
        if split_name in dataset:
            yielded_splits.add(split_name)
            yield split_name, dataset[split_name]

    for split_name, split_dataset in dataset.items():
        if split_name not in yielded_splits:
            yield split_name, split_dataset


def _build_preview(
    split_dataset: Any,
    *,
    split_name: str,
    preview_rows: int,
) -> list[dict[str, Any]]:
    """Return a small human-readable preview without changing raw records."""

    selected_count = min(len(split_dataset), preview_rows)
    preview: list[dict[str, Any]] = []

    for example in iter_examples(split_dataset, split=split_name, limit=selected_count):
        preview.append(
            {
                "source_index": example.source_index,
                "question": example.question,
                "correct_answer": example.correct_answer,
                "distractors": list(example.distractors),
                "has_support": bool(example.support),
            }
        )

    return preview


def _column_names(split_dataset: Any) -> list[str]:
    """Read column names from HuggingFace datasets or simple test doubles."""

    column_names = getattr(split_dataset, "column_names", None)
    if column_names is not None:
        return list(column_names)

    if len(split_dataset) == 0:
        return []

    return list(_get_record(split_dataset, 0).keys())


def _missing_required_columns(split_dataset: Any) -> list[str]:
    """Return required SciQ columns absent from a split."""

    columns = set(_column_names(split_dataset))
    return sorted(set(REQUIRED_COLUMNS) - columns)


def _get_record(split_dataset: Any, source_index: int) -> Mapping[str, Any]:
    """Fetch one row and ensure it behaves like a mapping."""

    record = split_dataset[source_index]
    if not isinstance(record, Mapping):
        raise TypeError(f"Expected row {source_index} to be a mapping, got {type(record)!r}")
    return record


def _clean_text(value: Any) -> str:
    """Normalize null-ish fields to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for duplicate/leakage checks."""

    cleaned_text = _clean_text(value).lower()
    return re.sub(r"\s+", " ", cleaned_text)


def _safe_average(total: int, count: int) -> float:
    """Avoid division by zero for empty splits."""

    if count == 0:
        return 0.0
    return round(total / count, 2)


if __name__ == "__main__":
    raise SystemExit(main())
