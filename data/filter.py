"""Quality filtering and deduplication for raw SciQ examples.

This module keeps filtering separate from formatting so every later artifact can
trace back to a raw question, answer, split, and source row. That separation is
important for leakage control: we remove duplicates before creating instruction
records or preference pairs.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from data.loader import (
    DEFAULT_DATASET_NAME,
    DEFAULT_SPLITS,
    SciQExample,
    load_sciq_dataset,
    validate_sciq_schema,
)


@dataclass(frozen=True)
class FilterConfig:
    """Thresholds and switches for conservative SciQ quality filtering."""

    min_question_chars: int = 8
    max_question_chars: int = 512
    min_answer_chars: int = 1
    max_answer_chars: int = 128
    require_support: bool = False
    min_support_chars: int = 0
    require_distractors: bool = True
    deduplicate_within_split: bool = True
    deduplicate_across_splits: bool = True


@dataclass(frozen=True)
class FilterDecision:
    """Result of applying quality checks to one example."""

    keep: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class FilterStats:
    """Aggregate statistics for one filtered split."""

    split: str
    total_rows: int
    kept_rows: int
    dropped_rows: int
    drop_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def kept_fraction(self) -> float:
        """Return the retained proportion for quick sanity checks."""

        if self.total_rows == 0:
            return 0.0
        return round(self.kept_rows / self.total_rows, 4)


@dataclass(frozen=True)
class FilteredSplit:
    """Filtered records, dropped-row audit trail, and split-level stats."""

    split: str
    records: list[dict[str, Any]]
    dropped: list[dict[str, Any]]
    stats: FilterStats


def filter_dataset(
    dataset: Mapping[str, Any],
    *,
    config: FilterConfig | None = None,
    split_order: Sequence[str] = DEFAULT_SPLITS,
    scan_limit: int | None = None,
) -> dict[str, FilteredSplit]:
    """Filter all dataset splits while preserving train/val/test boundaries."""

    active_config = config or FilterConfig()
    filtered_splits: dict[str, FilteredSplit] = {}
    seen_across_splits: set[str] = set()

    for split_name, split_dataset in _iter_ordered_splits(dataset, split_order):
        filtered_split = filter_split(
            split_dataset,
            split_name=split_name,
            config=active_config,
            seen_across_splits=seen_across_splits,
            scan_limit=scan_limit,
        )
        filtered_splits[split_name] = filtered_split

        if active_config.deduplicate_across_splits:
            for record in filtered_split.records:
                seen_across_splits.add(_normalize_for_matching(record["question"]))

    return filtered_splits


def filter_split(
    split_dataset: Any,
    *,
    split_name: str,
    config: FilterConfig | None = None,
    seen_across_splits: set[str] | None = None,
    scan_limit: int | None = None,
) -> FilteredSplit:
    """Filter one SciQ split and retain a reasoned audit trail."""

    active_config = config or FilterConfig()
    previous_questions = seen_across_splits or set()
    seen_within_split: set[str] = set()
    records: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    drop_counter: Counter[str] = Counter()

    row_count = len(split_dataset)
    scanned_count = row_count if scan_limit is None else min(row_count, scan_limit)

    for source_index in range(scanned_count):
        raw_record = split_dataset[source_index]
        example = SciQExample.from_record(
            raw_record,
            split=split_name,
            source_index=source_index,
        )
        decision = evaluate_example(
            example,
            config=active_config,
            seen_within_split=seen_within_split,
            seen_across_splits=previous_questions,
        )

        normalized_question = _normalize_for_matching(example.question)
        if decision.keep:
            records.append(example_to_record(example))
            seen_within_split.add(normalized_question)
        else:
            dropped.append(
                {
                    "split": split_name,
                    "source_index": source_index,
                    "question": example.question,
                    "reasons": list(decision.reasons),
                }
            )
            drop_counter.update(decision.reasons)

    stats = FilterStats(
        split=split_name,
        total_rows=scanned_count,
        kept_rows=len(records),
        dropped_rows=len(dropped),
        drop_reasons=dict(sorted(drop_counter.items())),
    )

    return FilteredSplit(split=split_name, records=records, dropped=dropped, stats=stats)


def evaluate_example(
    example: SciQExample,
    *,
    config: FilterConfig | None = None,
    seen_within_split: set[str] | None = None,
    seen_across_splits: set[str] | None = None,
) -> FilterDecision:
    """Return keep/drop decision and explicit reasons for one example."""

    active_config = config or FilterConfig()
    reasons: list[str] = []
    normalized_question = _normalize_for_matching(example.question)
    normalized_answer = _normalize_for_matching(example.correct_answer)
    normalized_distractors = [_normalize_for_matching(value) for value in example.distractors]

    if not normalized_question:
        reasons.append("missing_question")
    elif len(example.question) < active_config.min_question_chars:
        reasons.append("question_too_short")
    elif len(example.question) > active_config.max_question_chars:
        reasons.append("question_too_long")

    if not normalized_answer:
        reasons.append("missing_answer")
    elif len(example.correct_answer) < active_config.min_answer_chars:
        reasons.append("answer_too_short")
    elif len(example.correct_answer) > active_config.max_answer_chars:
        reasons.append("answer_too_long")

    if active_config.require_support and not example.support:
        reasons.append("missing_support")
    elif active_config.min_support_chars and len(example.support) < active_config.min_support_chars:
        reasons.append("support_too_short")

    if active_config.require_distractors:
        if any(not distractor for distractor in normalized_distractors):
            reasons.append("missing_distractor")
        if normalized_answer and normalized_answer in normalized_distractors:
            reasons.append("answer_repeated_as_distractor")
        if _has_duplicates([value for value in normalized_distractors if value]):
            reasons.append("duplicate_distractors")

    if active_config.deduplicate_within_split and normalized_question in (seen_within_split or set()):
        reasons.append("duplicate_question_within_split")

    if active_config.deduplicate_across_splits and normalized_question in (seen_across_splits or set()):
        reasons.append("duplicate_question_across_splits")

    return FilterDecision(keep=not reasons, reasons=tuple(reasons))


def example_to_record(example: SciQExample) -> dict[str, Any]:
    """Convert a normalized example into the filtered raw JSONL schema."""

    return {
        "id": _build_record_id(example),
        "split": example.split,
        "source_index": example.source_index,
        "question": example.question,
        "correct_answer": example.correct_answer,
        "distractors": list(example.distractors),
        "support": example.support,
    }


def save_filtered_dataset(
    filtered_dataset: Mapping[str, FilteredSplit],
    output_dir: str | Path,
    *,
    include_dropped: bool = True,
) -> dict[str, Path]:
    """Save filtered JSONL files plus stats for reproducibility."""

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    written_paths: dict[str, Path] = {}
    stats_payload: dict[str, Any] = {}

    for split_name, filtered_split in filtered_dataset.items():
        split_path = output_path / f"{split_name}.jsonl"
        _write_jsonl(split_path, filtered_split.records)
        written_paths[f"{split_name}_records"] = split_path
        stats_payload[split_name] = asdict(filtered_split.stats)
        stats_payload[split_name]["kept_fraction"] = filtered_split.stats.kept_fraction

        if include_dropped:
            dropped_path = output_path / f"{split_name}_dropped.jsonl"
            _write_jsonl(dropped_path, filtered_split.dropped)
            written_paths[f"{split_name}_dropped"] = dropped_path

    stats_path = output_path / "filter_stats.json"
    stats_path.write_text(json.dumps(stats_payload, indent=2, sort_keys=True) + "\n")
    written_paths["stats"] = stats_path

    return written_paths


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for filtering SciQ."""

    parser = argparse.ArgumentParser(description="Filter and deduplicate raw SciQ examples.")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--scan-limit", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/data/filtered_raw"))
    parser.add_argument("--require-support", action="store_true")
    parser.add_argument("--min-support-chars", type=int, default=0)
    parser.add_argument("--no-cross-split-dedupe", action="store_true")
    parser.add_argument("--no-dropped-files", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the SciQ filter from the command line."""

    args = build_arg_parser().parse_args(argv)
    dataset = load_sciq_dataset(
        args.dataset_name,
        cache_dir=args.cache_dir,
        revision=args.revision,
    )
    validate_sciq_schema(dataset)

    config = FilterConfig(
        require_support=args.require_support,
        min_support_chars=args.min_support_chars,
        deduplicate_across_splits=not args.no_cross_split_dedupe,
    )
    filtered_dataset = filter_dataset(dataset, config=config, scan_limit=args.scan_limit)
    written_paths = save_filtered_dataset(
        filtered_dataset,
        args.output_dir,
        include_dropped=not args.no_dropped_files,
    )

    for split_name, filtered_split in filtered_dataset.items():
        stats = filtered_split.stats
        print(
            f"{split_name}: kept {stats.kept_rows}/{stats.total_rows} "
            f"({stats.kept_fraction:.2%}); dropped reasons={stats.drop_reasons}"
        )
    print(f"Wrote filtered artifacts to {args.output_dir}")
    print(f"Stats file: {written_paths['stats']}")
    return 0


def _iter_ordered_splits(
    dataset: Mapping[str, Any],
    split_order: Sequence[str],
) -> Iterable[tuple[str, Any]]:
    """Yield known splits first so train duplicates are removed from later splits."""

    yielded_splits: set[str] = set()
    for split_name in split_order:
        if split_name in dataset:
            yielded_splits.add(split_name)
            yield split_name, dataset[split_name]

    for split_name, split_dataset in dataset.items():
        if split_name not in yielded_splits:
            yield split_name, split_dataset


def _build_record_id(example: SciQExample) -> str:
    """Build a stable ID from split and original row index."""

    split_name = example.split or "unknown"
    source_index = 0 if example.source_index is None else example.source_index
    return f"sciq-{split_name}-{source_index:06d}"


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for duplicate and option-equivalence checks."""

    cleaned_text = "" if value is None else str(value).strip().lower()
    return re.sub(r"\s+", " ", cleaned_text)


def _has_duplicates(values: Sequence[str]) -> bool:
    """Return True when normalized non-empty values repeat."""

    return len(set(values)) != len(values)


def _write_jsonl(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    """Write records as newline-delimited JSON."""

    with path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
