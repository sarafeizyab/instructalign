"""Ablation analysis for SFT-only vs SFT+DPO outputs.

This module compares two prediction files on the same held-out examples. It is
not a replacement for human/GPT-4 judging, but it gives a fast, deterministic
view of whether DPO improved exactness, concision, and hallucination behavior.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from evaluation.metrics import ExampleMetrics, aggregate_metrics, evaluate_example


Winner = Literal["left", "right", "tie"]


@dataclass(frozen=True)
class PairwiseScores:
    """Scalar scores and metrics for one model output."""

    score: float
    metrics: ExampleMetrics


@dataclass(frozen=True)
class PairwiseComparison:
    """Per-example comparison between two model outputs."""

    id: str
    question: str
    reference: str
    left_prediction: str
    right_prediction: str
    winner: Winner
    reason: str
    left_score: float
    right_score: float
    score_delta_right_minus_left: float
    left_metrics: dict[str, Any]
    right_metrics: dict[str, Any]


@dataclass(frozen=True)
class AblationSummary:
    """Aggregate SFT-vs-DPO ablation summary."""

    left_model: str
    right_model: str
    num_examples: int
    left_wins: int
    right_wins: int
    ties: int
    left_win_rate: float
    right_win_rate: float
    tie_rate: float
    average_score_delta_right_minus_left: float
    metric_deltas_right_minus_left: dict[str, float]


@dataclass(frozen=True)
class AblationResult:
    """Serializable ablation report."""

    summary: AblationSummary
    comparisons: list[PairwiseComparison]
    left_aggregate: dict[str, Any]
    right_aggregate: dict[str, Any]


def run_ablation(
    left_predictions_path: str | Path,
    right_predictions_path: str | Path,
    *,
    output_dir: str | Path,
    left_name: str | None = None,
    right_name: str | None = None,
) -> AblationResult:
    """Compare two prediction files and save JSON/Markdown artifacts."""

    left_rows = read_jsonl(left_predictions_path)
    right_rows = read_jsonl(right_predictions_path)
    paired_rows = align_prediction_rows(left_rows, right_rows)
    if not paired_rows:
        raise ValueError("No overlapping prediction IDs found for ablation")

    comparisons = [
        compare_prediction_pair(left_row, right_row)
        for left_row, right_row in paired_rows
    ]
    left_model = left_name or infer_model_name(left_rows, fallback="left")
    right_model = right_name or infer_model_name(right_rows, fallback="right")
    left_metrics = [comparison.left_metrics for comparison in comparisons]
    right_metrics = [comparison.right_metrics for comparison in comparisons]
    left_aggregate = aggregate_metrics_dict(left_metrics)
    right_aggregate = aggregate_metrics_dict(right_metrics)
    summary = summarize_comparisons(
        comparisons,
        left_model=left_model,
        right_model=right_model,
        left_aggregate=left_aggregate,
        right_aggregate=right_aggregate,
    )
    result = AblationResult(
        summary=summary,
        comparisons=comparisons,
        left_aggregate=left_aggregate,
        right_aggregate=right_aggregate,
    )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    save_ablation_json(result, output_path / "ablation_report.json")
    save_ablation_markdown(result, output_path / "ablation_summary.md")
    return result


def compare_prediction_pair(
    left_row: Mapping[str, Any],
    right_row: Mapping[str, Any],
    *,
    tie_threshold: float = 0.025,
) -> PairwiseComparison:
    """Compare two predictions for the same example."""

    example_id = str(left_row.get("id"))
    question = _clean_text(left_row.get("question") or right_row.get("question"))
    reference = _clean_text(left_row.get("reference") or right_row.get("reference"))
    support = _clean_text(left_row.get("support") or right_row.get("support"))
    left_prediction = _clean_text(left_row.get("prediction"))
    right_prediction = _clean_text(right_row.get("prediction"))

    left_scores = score_prediction(
        prediction=left_prediction,
        reference=reference,
        support=support,
        example_id=example_id,
    )
    right_scores = score_prediction(
        prediction=right_prediction,
        reference=reference,
        support=support,
        example_id=example_id,
    )
    delta = round(right_scores.score - left_scores.score, 4)

    if abs(delta) <= tie_threshold:
        winner: Winner = "tie"
        reason = "scores_within_tie_threshold"
    elif delta > 0:
        winner = "right"
        reason = explain_win(right_scores.metrics, left_scores.metrics)
    else:
        winner = "left"
        reason = explain_win(left_scores.metrics, right_scores.metrics)

    return PairwiseComparison(
        id=example_id,
        question=question,
        reference=reference,
        left_prediction=left_prediction,
        right_prediction=right_prediction,
        winner=winner,
        reason=reason,
        left_score=left_scores.score,
        right_score=right_scores.score,
        score_delta_right_minus_left=delta,
        left_metrics=asdict(left_scores.metrics),
        right_metrics=asdict(right_scores.metrics),
    )


def score_prediction(
    *,
    prediction: str,
    reference: str,
    support: str,
    example_id: str | None = None,
) -> PairwiseScores:
    """Compute a transparent scalar preference score from QA metrics."""

    metrics = evaluate_example(
        prediction=prediction,
        reference=reference,
        support=support,
        example_id=example_id,
    )
    verbosity_penalty = max(0, metrics.answer_tokens - 12) * 0.015
    score = (
        3.0 * metrics.exact_match
        + 1.0 * metrics.token_f1
        + 1.0 * metrics.rouge_l
        - 1.0 * float(metrics.hallucination_flag)
        - 0.75 * float(metrics.refusal_flag)
        - verbosity_penalty
    )
    return PairwiseScores(score=round(score, 4), metrics=metrics)


def explain_win(winner_metrics: ExampleMetrics, loser_metrics: ExampleMetrics) -> str:
    """Return a short reason why one prediction won."""

    if winner_metrics.exact_match > loser_metrics.exact_match:
        return "higher_exact_match"
    if winner_metrics.hallucination_flag != loser_metrics.hallucination_flag:
        return "lower_hallucination"
    if winner_metrics.refusal_flag != loser_metrics.refusal_flag:
        return "lower_refusal"
    if winner_metrics.token_f1 > loser_metrics.token_f1:
        return "higher_token_f1"
    if winner_metrics.rouge_l > loser_metrics.rouge_l:
        return "higher_rouge_l"
    if winner_metrics.answer_tokens < loser_metrics.answer_tokens:
        return "more_concise"
    return "higher_composite_score"


def summarize_comparisons(
    comparisons: Sequence[PairwiseComparison],
    *,
    left_model: str,
    right_model: str,
    left_aggregate: Mapping[str, Any],
    right_aggregate: Mapping[str, Any],
) -> AblationSummary:
    """Aggregate pairwise comparison outcomes."""

    left_wins = sum(1 for comparison in comparisons if comparison.winner == "left")
    right_wins = sum(1 for comparison in comparisons if comparison.winner == "right")
    ties = sum(1 for comparison in comparisons if comparison.winner == "tie")
    num_examples = len(comparisons)
    metric_names = (
        "exact_match",
        "token_f1",
        "rouge_l",
        "hallucination_rate",
        "refusal_rate",
        "average_answer_tokens",
    )
    metric_deltas = {
        metric_name: round(float(right_aggregate[metric_name]) - float(left_aggregate[metric_name]), 4)
        for metric_name in metric_names
    }

    return AblationSummary(
        left_model=left_model,
        right_model=right_model,
        num_examples=num_examples,
        left_wins=left_wins,
        right_wins=right_wins,
        ties=ties,
        left_win_rate=_safe_rate(left_wins, num_examples),
        right_win_rate=_safe_rate(right_wins, num_examples),
        tie_rate=_safe_rate(ties, num_examples),
        average_score_delta_right_minus_left=_mean(
            comparison.score_delta_right_minus_left for comparison in comparisons
        ),
        metric_deltas_right_minus_left=metric_deltas,
    )


def aggregate_metrics_dict(metric_dicts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate dictionaries produced from ExampleMetrics."""

    metrics = [
        ExampleMetrics(
            id=metric.get("id"),
            exact_match=float(metric["exact_match"]),
            token_f1=float(metric["token_f1"]),
            rouge_l=float(metric["rouge_l"]),
            hallucination_flag=bool(metric["hallucination_flag"]),
            refusal_flag=bool(metric["refusal_flag"]),
            answer_chars=int(metric["answer_chars"]),
            answer_tokens=int(metric["answer_tokens"]),
        )
        for metric in metric_dicts
    ]
    return asdict(aggregate_metrics(metrics))


def align_prediction_rows(
    left_rows: Sequence[Mapping[str, Any]],
    right_rows: Sequence[Mapping[str, Any]],
) -> list[tuple[Mapping[str, Any], Mapping[str, Any]]]:
    """Align prediction rows by ID while preserving left-file order."""

    right_by_id = {str(row.get("id")): row for row in right_rows}
    paired_rows: list[tuple[Mapping[str, Any], Mapping[str, Any]]] = []
    for left_row in left_rows:
        row_id = str(left_row.get("id"))
        if row_id in right_by_id:
            paired_rows.append((left_row, right_by_id[row_id]))
    return paired_rows


def infer_model_name(rows: Sequence[Mapping[str, Any]], *, fallback: str) -> str:
    """Infer model name from a prediction file."""

    for row in rows:
        model_name = _clean_text(row.get("model"))
        if model_name:
            return model_name
    return fallback


def save_ablation_json(result: AblationResult, output_path: str | Path) -> Path:
    """Save full ablation result as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": asdict(result.summary),
        "left_aggregate": result.left_aggregate,
        "right_aggregate": result.right_aggregate,
        "comparisons": [asdict(comparison) for comparison in result.comparisons],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def save_ablation_markdown(result: AblationResult, output_path: str | Path) -> Path:
    """Save a README-ready ablation summary."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = result.summary
    lines = [
        "# DPO Ablation Summary",
        "",
        f"Compared `{summary.left_model}` vs `{summary.right_model}` on {summary.num_examples} examples.",
        "",
        "| Outcome | Count | Rate |",
        "|---|---:|---:|",
        f"| {summary.left_model} wins | {summary.left_wins} | {summary.left_win_rate:.4f} |",
        f"| {summary.right_model} wins | {summary.right_wins} | {summary.right_win_rate:.4f} |",
        f"| Ties | {summary.ties} | {summary.tie_rate:.4f} |",
        "",
        "| Metric Δ (right-left) | Value |",
        "|---|---:|",
    ]
    for metric_name, delta in summary.metric_deltas_right_minus_left.items():
        lines.append(f"| {metric_name} | {delta:.4f} |")
    lines.extend(
        [
            "",
            f"Average composite score delta (right-left): `{summary.average_score_delta_right_minus_left:.4f}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def resolve_prediction_paths(
    *,
    evaluation_dir: Path,
    left_predictions: Path | None,
    right_predictions: Path | None,
    left_slug: str,
    right_slug: str,
) -> tuple[Path, Path]:
    """Resolve explicit or evaluation-dir-relative prediction paths."""

    left_path = left_predictions or evaluation_dir / f"predictions_{left_slug}.jsonl"
    right_path = right_predictions or evaluation_dir / f"predictions_{right_slug}.jsonl"
    if not left_path.exists():
        raise FileNotFoundError(f"Left predictions file does not exist: {left_path}")
    if not right_path.exists():
        raise FileNotFoundError(f"Right predictions file does not exist: {right_path}")
    return left_path, right_path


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


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI for SFT-vs-DPO ablations."""

    parser = argparse.ArgumentParser(description="Compare SFT-only vs SFT+DPO prediction files.")
    parser.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/evaluation/harness_dry_run"))
    parser.add_argument("--left-predictions", type=Path, default=None)
    parser.add_argument("--right-predictions", type=Path, default=None)
    parser.add_argument("--left-slug", default="sft_mock")
    parser.add_argument("--right-slug", default="sft_dpo_mock")
    parser.add_argument("--left-name", default=None)
    parser.add_argument("--right-name", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation/ablation_dry_run"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run an ablation analysis and print the summary."""

    args = build_arg_parser().parse_args(argv)
    left_path, right_path = resolve_prediction_paths(
        evaluation_dir=args.evaluation_dir,
        left_predictions=args.left_predictions,
        right_predictions=args.right_predictions,
        left_slug=args.left_slug,
        right_slug=args.right_slug,
    )
    result = run_ablation(
        left_path,
        right_path,
        output_dir=args.output_dir,
        left_name=args.left_name,
        right_name=args.right_name,
    )
    print(json.dumps(asdict(result.summary), indent=2, sort_keys=True))
    print(f"Wrote ablation report to {Path(args.output_dir) / 'ablation_report.json'}")
    print(f"Wrote ablation summary to {Path(args.output_dir) / 'ablation_summary.md'}")
    return 0


def _safe_rate(count: int, total: int) -> float:
    """Return rounded fraction with empty-set protection."""

    if total == 0:
        return 0.0
    return round(count / total, 4)


def _mean(values: Sequence[float] | Any) -> float:
    """Return rounded mean for any finite iterable."""

    materialized_values = list(values)
    if not materialized_values:
        return 0.0
    return round(sum(materialized_values) / len(materialized_values), 4)


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


if __name__ == "__main__":
    raise SystemExit(main())
