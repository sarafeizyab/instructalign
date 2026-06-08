"""End-to-end Day 1 data preparation pipeline for InstructAlign.

This command wires together the focused data modules:
loader -> filter -> formatter -> splitter.
Each step writes its own artifacts so failures are easy to inspect and rerun.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Sequence

from data.filter import FilterConfig, filter_dataset, save_filtered_dataset
from data.formatter import FormatterConfig, format_dataset_from_dir
from data.loader import (
    DEFAULT_DATASET_NAME,
    load_sciq_dataset,
    save_summary,
    summarize_dataset,
    validate_sciq_schema,
)
from data.splitter import SplitterConfig, split_dataset_from_dir


@dataclass(frozen=True)
class DataPipelineConfig:
    """Top-level configuration for the Day 1 data pipeline."""

    dataset_name: str = DEFAULT_DATASET_NAME
    output_root: Path = Path("artifacts/data")
    cache_dir: Path | None = None
    revision: str | None = None
    scan_limit: int | None = None
    preview_rows: int = 3
    require_support: bool = False
    min_support_chars: int = 0
    template: str = "alpaca"
    answer_style: str = "concise_explanation"
    include_context: bool = True
    max_context_chars: int = 1_200
    max_explanation_chars: int = 280
    seed: int = 42


@dataclass(frozen=True)
class PipelineStepResult:
    """Runtime and artifact paths for one pipeline step."""

    name: str
    seconds: float
    artifacts: dict[str, str]
    summary: dict[str, Any]


@dataclass(frozen=True)
class DataPipelineResult:
    """Serializable manifest for the full Day 1 data pipeline."""

    dataset_name: str
    output_root: str
    scan_limit: int | None
    steps: list[PipelineStepResult]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return asdict(self)


def run_data_pipeline(config: DataPipelineConfig | None = None) -> DataPipelineResult:
    """Run raw inspection, filtering, formatting, and split validation."""

    active_config = config or DataPipelineConfig()
    output_root = Path(active_config.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    steps: list[PipelineStepResult] = []

    dataset, load_step = _timed_step(
        "load_and_inspect",
        lambda: _load_and_inspect(active_config, output_root),
    )
    steps.append(load_step)

    filtered_dir = output_root / "filtered_raw"
    _, filter_step = _timed_step(
        "filter",
        lambda: (None, _filter(active_config, dataset, filtered_dir)),
    )
    steps.append(filter_step)

    formatted_dir = output_root / f"sft_{active_config.template}"
    _, formatter_step = _timed_step(
        "format",
        lambda: (None, _format(active_config, filtered_dir, formatted_dir)),
    )
    steps.append(formatter_step)

    final_dir = output_root / "sft_final"
    _, splitter_step = _timed_step(
        "split",
        lambda: (None, _split(active_config, formatted_dir, final_dir)),
    )
    steps.append(splitter_step)

    result = DataPipelineResult(
        dataset_name=active_config.dataset_name,
        output_root=str(output_root),
        scan_limit=active_config.scan_limit,
        steps=steps,
    )
    manifest_path = output_root / "pipeline_manifest.json"
    manifest_path.write_text(json.dumps(result.to_dict(), indent=2, sort_keys=True) + "\n")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for the full data pipeline."""

    parser = argparse.ArgumentParser(description="Run the full InstructAlign Day 1 data pipeline.")
    parser.add_argument("--dataset-name", default=DEFAULT_DATASET_NAME)
    parser.add_argument("--output-root", type=Path, default=Path("artifacts/data"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--revision", default=None)
    parser.add_argument("--scan-limit", type=int, default=None)
    parser.add_argument("--preview-rows", type=int, default=3)
    parser.add_argument("--require-support", action="store_true")
    parser.add_argument("--min-support-chars", type=int, default=0)
    parser.add_argument("--template", choices=("alpaca", "chatml"), default="alpaca")
    parser.add_argument(
        "--answer-style",
        choices=("answer_only", "concise_explanation"),
        default="concise_explanation",
    )
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--max-context-chars", type=int, default=1_200)
    parser.add_argument("--max-explanation-chars", type=int, default=280)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the data pipeline and print a compact step summary."""

    args = build_arg_parser().parse_args(argv)
    config = DataPipelineConfig(
        dataset_name=args.dataset_name,
        output_root=args.output_root,
        cache_dir=args.cache_dir,
        revision=args.revision,
        scan_limit=args.scan_limit,
        preview_rows=args.preview_rows,
        require_support=args.require_support,
        min_support_chars=args.min_support_chars,
        template=args.template,
        answer_style=args.answer_style,
        include_context=not args.no_context,
        max_context_chars=args.max_context_chars,
        max_explanation_chars=args.max_explanation_chars,
        seed=args.seed,
    )
    result = run_data_pipeline(config)

    for step in result.steps:
        print(f"{step.name}: {step.seconds:.2f}s; artifacts={step.artifacts}")
        if step.summary:
            print(f"  summary={step.summary}")
    print(f"Wrote pipeline manifest to {Path(result.output_root) / 'pipeline_manifest.json'}")
    return 0


def _load_and_inspect(
    config: DataPipelineConfig,
    output_root: Path,
) -> tuple[Any, PipelineStepResult]:
    """Load SciQ, validate raw schema, and save an inspection summary."""

    dataset = load_sciq_dataset(
        config.dataset_name,
        cache_dir=config.cache_dir,
        revision=config.revision,
    )
    validate_sciq_schema(dataset)
    summary = summarize_dataset(
        dataset,
        dataset_name=config.dataset_name,
        preview_rows=config.preview_rows,
        scan_limit=config.scan_limit,
    )
    summary_path = save_summary(summary, output_root / "raw_sciq_summary.json")

    split_rows = {
        split_name: split_summary.num_rows
        for split_name, split_summary in summary.splits.items()
    }
    return dataset, PipelineStepResult(
        name="load_and_inspect",
        seconds=0.0,
        artifacts={"raw_summary": str(summary_path)},
        summary={
            "split_rows": split_rows,
            "cross_split_question_overlaps": summary.cross_split_question_overlaps,
        },
    )


def _filter(
    config: DataPipelineConfig,
    dataset: Any,
    filtered_dir: Path,
) -> PipelineStepResult:
    """Apply quality filters and save filtered raw JSONL files."""

    filter_config = FilterConfig(
        require_support=config.require_support,
        min_support_chars=config.min_support_chars,
    )
    filtered_dataset = filter_dataset(
        dataset,
        config=filter_config,
        scan_limit=config.scan_limit,
    )
    written_paths = save_filtered_dataset(filtered_dataset, filtered_dir)

    return PipelineStepResult(
        name="filter",
        seconds=0.0,
        artifacts={key: str(path) for key, path in written_paths.items()},
        summary={
            split_name: {
                "kept_rows": split.stats.kept_rows,
                "dropped_rows": split.stats.dropped_rows,
                "drop_reasons": split.stats.drop_reasons,
            }
            for split_name, split in filtered_dataset.items()
        },
    )


def _format(
    config: DataPipelineConfig,
    filtered_dir: Path,
    formatted_dir: Path,
) -> PipelineStepResult:
    """Format filtered raw records as SFT instruction examples."""

    formatter_config = FormatterConfig(
        template=config.template,  # argparse constrains this to supported values.
        answer_style=config.answer_style,  # argparse constrains this to supported values.
        include_context=config.include_context,
        max_context_chars=config.max_context_chars,
        max_explanation_chars=config.max_explanation_chars,
    )
    stats_by_split = format_dataset_from_dir(
        filtered_dir,
        formatted_dir,
        config=formatter_config,
    )

    return PipelineStepResult(
        name="format",
        seconds=0.0,
        artifacts={
            "output_dir": str(formatted_dir),
            "stats": str(formatted_dir / "format_stats.json"),
        },
        summary={
            split_name: {
                "formatted_records": stats.formatted_records,
                "records_with_context": stats.records_with_context,
                "average_input_chars": stats.average_input_chars,
                "average_output_chars": stats.average_output_chars,
            }
            for split_name, stats in stats_by_split.items()
        },
    )


def _split(
    config: DataPipelineConfig,
    formatted_dir: Path,
    final_dir: Path,
) -> PipelineStepResult:
    """Preserve and validate final SFT splits."""

    splitter_config = SplitterConfig(seed=config.seed)
    split_manifest = split_dataset_from_dir(
        formatted_dir,
        final_dir,
        config=splitter_config,
    )

    return PipelineStepResult(
        name="split",
        seconds=0.0,
        artifacts={
            "output_dir": str(final_dir),
            "manifest": str(final_dir / "split_manifest.json"),
        },
        summary={
            "split_rows": {
                split_name: stats.num_records
                for split_name, stats in split_manifest.split_stats.items()
            },
            "cross_split_question_overlaps": split_manifest.cross_split_question_overlaps,
        },
    )


def _timed_step(name: str, step_fn):
    """Run one step and attach elapsed time to its result."""

    start_time = perf_counter()
    payload, step_result = step_fn()
    elapsed = round(perf_counter() - start_time, 2)
    return payload, PipelineStepResult(
        name=name,
        seconds=elapsed,
        artifacts=step_result.artifacts,
        summary=step_result.summary,
    )


if __name__ == "__main__":
    raise SystemExit(main())
