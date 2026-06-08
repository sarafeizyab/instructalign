"""Optional LLM-as-judge preference scoring.

This module compares two prediction files on the same prompts. It has a local
heuristic provider for reproducible smoke tests and an optional OpenAI provider
for portfolio-grade GPT-style judging with structured JSON outputs.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

from evaluation.ablation import align_prediction_rows, read_jsonl, resolve_prediction_paths
from evaluation.metrics import evaluate_example


Winner = Literal["left", "right", "tie"]
JudgeProviderName = Literal["heuristic", "openai"]


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration for pairwise judge runs."""

    provider: JudgeProviderName = "heuristic"
    model: str = "gpt-4o-mini"
    output_dir: Path = Path("artifacts/evaluation/judge_dry_run")
    limit: int | None = None
    temperature: float = 0.0
    max_output_tokens: int = 500


@dataclass(frozen=True)
class JudgeDecision:
    """One pairwise model-judged decision."""

    id: str
    question: str
    reference: str
    left_model: str
    right_model: str
    left_prediction: str
    right_prediction: str
    winner: Winner
    left_accuracy: int
    right_accuracy: int
    left_helpfulness: int
    right_helpfulness: int
    left_conciseness: int
    right_conciseness: int
    rationale: str
    provider: str
    judge_model: str


@dataclass(frozen=True)
class JudgeSummary:
    """Aggregate judge win-rate summary."""

    left_model: str
    right_model: str
    provider: str
    judge_model: str
    num_examples: int
    left_wins: int
    right_wins: int
    ties: int
    left_win_rate: float
    right_win_rate: float
    tie_rate: float
    average_left_accuracy: float
    average_right_accuracy: float
    average_left_helpfulness: float
    average_right_helpfulness: float
    average_left_conciseness: float
    average_right_conciseness: float


@dataclass(frozen=True)
class JudgeResult:
    """Serializable judge report."""

    summary: JudgeSummary
    decisions: list[JudgeDecision]


class PairwiseJudge(Protocol):
    """Common interface for heuristic and API-backed judges."""

    def judge(self, left_row: Mapping[str, Any], right_row: Mapping[str, Any]) -> JudgeDecision:
        """Judge two predictions for the same example."""


class HeuristicPairwiseJudge:
    """Local deterministic judge based on the project QA metrics."""

    def __init__(self, *, left_model: str, right_model: str) -> None:
        self.left_model = left_model
        self.right_model = right_model

    def judge(self, left_row: Mapping[str, Any], right_row: Mapping[str, Any]) -> JudgeDecision:
        """Judge one pair locally without external APIs."""

        example_id = str(left_row.get("id"))
        question = _clean_text(left_row.get("question") or right_row.get("question"))
        reference = _clean_text(left_row.get("reference") or right_row.get("reference"))
        support = _clean_text(left_row.get("support") or right_row.get("support"))
        left_prediction = _clean_text(left_row.get("prediction"))
        right_prediction = _clean_text(right_row.get("prediction"))
        left_metrics = evaluate_example(
            prediction=left_prediction,
            reference=reference,
            support=support,
            example_id=example_id,
        )
        right_metrics = evaluate_example(
            prediction=right_prediction,
            reference=reference,
            support=support,
            example_id=example_id,
        )
        left_scores = score_metric_bundle(left_metrics)
        right_scores = score_metric_bundle(right_metrics)
        left_total = left_scores["accuracy"] + left_scores["helpfulness"] + left_scores["conciseness"]
        right_total = right_scores["accuracy"] + right_scores["helpfulness"] + right_scores["conciseness"]

        if abs(right_total - left_total) <= 1:
            winner: Winner = "tie"
            rationale = "The answers are close under exactness, support, and concision heuristics."
        elif right_total > left_total:
            winner = "right"
            rationale = explain_heuristic_win(right_scores, left_scores)
        else:
            winner = "left"
            rationale = explain_heuristic_win(left_scores, right_scores)

        return JudgeDecision(
            id=example_id,
            question=question,
            reference=reference,
            left_model=self.left_model,
            right_model=self.right_model,
            left_prediction=left_prediction,
            right_prediction=right_prediction,
            winner=winner,
            left_accuracy=left_scores["accuracy"],
            right_accuracy=right_scores["accuracy"],
            left_helpfulness=left_scores["helpfulness"],
            right_helpfulness=right_scores["helpfulness"],
            left_conciseness=left_scores["conciseness"],
            right_conciseness=right_scores["conciseness"],
            rationale=rationale,
            provider="heuristic",
            judge_model="heuristic-v1",
        )


class OpenAIPairwiseJudge:
    """OpenAI structured-output judge for pairwise QA answer comparison."""

    def __init__(
        self,
        *,
        model: str,
        temperature: float,
        max_output_tokens: int,
        left_model: str,
        right_model: str,
    ) -> None:
        try:
            from openai import OpenAI
        except ImportError as error:
            raise RuntimeError(
                "OpenAI judge requires the optional OpenAI SDK. Install with "
                "`pip install -r requirements-eval.txt`."
            ) from error

        if not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required when using `--provider openai`.")

        self.client = OpenAI()
        self.model = model
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.left_model = left_model
        self.right_model = right_model

    def judge(self, left_row: Mapping[str, Any], right_row: Mapping[str, Any]) -> JudgeDecision:
        """Judge one pair with OpenAI Structured Outputs."""

        prompt_payload = build_judge_prompt(
            left_row,
            right_row,
            left_model=self.left_model,
            right_model=self.right_model,
        )
        response = self.client.responses.create(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are a strict scientific QA evaluator. Compare two answers to the same "
                        "question using the reference answer and support context. Prefer factual, "
                        "supported, concise answers. Do not reward unsupported extra claims."
                    ),
                },
                {"role": "user", "content": prompt_payload},
            ],
            text={"format": judge_response_schema()},
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
        )
        payload = json.loads(response.output_text)
        return decision_from_payload(
            payload,
            left_row,
            right_row,
            left_model=self.left_model,
            right_model=self.right_model,
            provider="openai",
            judge_model=self.model,
        )


def run_judge(
    left_predictions_path: str | Path,
    right_predictions_path: str | Path,
    *,
    config: JudgeConfig,
    left_name: str | None = None,
    right_name: str | None = None,
) -> JudgeResult:
    """Run pairwise judging and save JSON/Markdown artifacts."""

    left_rows = read_jsonl(left_predictions_path)
    right_rows = read_jsonl(right_predictions_path)
    paired_rows = align_prediction_rows(left_rows, right_rows)
    if config.limit is not None:
        paired_rows = paired_rows[: config.limit]
    if not paired_rows:
        raise ValueError("No overlapping prediction IDs found for judge run")

    left_model = left_name or infer_model_name(left_rows, fallback="left")
    right_model = right_name or infer_model_name(right_rows, fallback="right")
    judge = create_pairwise_judge(config, left_model=left_model, right_model=right_model)
    decisions = [judge.judge(left_row, right_row) for left_row, right_row in paired_rows]
    summary = summarize_judge_decisions(
        decisions,
        left_model=left_model,
        right_model=right_model,
        provider=config.provider,
        judge_model=config.model if config.provider == "openai" else "heuristic-v1",
    )
    result = JudgeResult(summary=summary, decisions=decisions)

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_judge_json(result, output_dir / "judge_report.json")
    save_judge_markdown(result, output_dir / "judge_summary.md")
    return result


def create_pairwise_judge(
    config: JudgeConfig,
    *,
    left_model: str,
    right_model: str,
) -> PairwiseJudge:
    """Create the requested judge provider."""

    if config.provider == "heuristic":
        return HeuristicPairwiseJudge(left_model=left_model, right_model=right_model)
    if config.provider == "openai":
        return OpenAIPairwiseJudge(
            model=config.model,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
            left_model=left_model,
            right_model=right_model,
        )
    raise ValueError(f"Unsupported judge provider: {config.provider}")


def build_judge_prompt(
    left_row: Mapping[str, Any],
    right_row: Mapping[str, Any],
    *,
    left_model: str,
    right_model: str,
) -> str:
    """Build the user prompt for pairwise judging."""

    return json.dumps(
        {
            "question": _clean_text(left_row.get("question") or right_row.get("question")),
            "reference_answer": _clean_text(left_row.get("reference") or right_row.get("reference")),
            "support_context": _clean_text(left_row.get("support") or right_row.get("support")),
            "answers": {
                "left": {
                    "model": left_model,
                    "text": _clean_text(left_row.get("prediction")),
                },
                "right": {
                    "model": right_model,
                    "text": _clean_text(right_row.get("prediction")),
                },
            },
            "scoring_instructions": {
                "accuracy": "0-5: factual correctness against the reference answer and context",
                "helpfulness": "0-5: directly answers the question without irrelevant content",
                "conciseness": "0-5: concise while preserving the needed answer",
                "winner": "left, right, or tie",
            },
        },
        ensure_ascii=False,
        indent=2,
    )


def judge_response_schema() -> dict[str, Any]:
    """Return OpenAI Responses API Structured Outputs schema."""

    return {
        "type": "json_schema",
        "name": "pairwise_judge_decision",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "winner": {"type": "string", "enum": ["left", "right", "tie"]},
                "left_accuracy": {"type": "integer", "minimum": 0, "maximum": 5},
                "right_accuracy": {"type": "integer", "minimum": 0, "maximum": 5},
                "left_helpfulness": {"type": "integer", "minimum": 0, "maximum": 5},
                "right_helpfulness": {"type": "integer", "minimum": 0, "maximum": 5},
                "left_conciseness": {"type": "integer", "minimum": 0, "maximum": 5},
                "right_conciseness": {"type": "integer", "minimum": 0, "maximum": 5},
                "rationale": {"type": "string"},
            },
            "required": [
                "winner",
                "left_accuracy",
                "right_accuracy",
                "left_helpfulness",
                "right_helpfulness",
                "left_conciseness",
                "right_conciseness",
                "rationale",
            ],
        },
    }


def decision_from_payload(
    payload: Mapping[str, Any],
    left_row: Mapping[str, Any],
    right_row: Mapping[str, Any],
    *,
    left_model: str,
    right_model: str,
    provider: str,
    judge_model: str,
) -> JudgeDecision:
    """Convert a structured judge response into a JudgeDecision."""

    winner = payload.get("winner")
    if winner not in {"left", "right", "tie"}:
        raise ValueError(f"Invalid judge winner: {winner!r}")

    return JudgeDecision(
        id=str(left_row.get("id")),
        question=_clean_text(left_row.get("question") or right_row.get("question")),
        reference=_clean_text(left_row.get("reference") or right_row.get("reference")),
        left_model=left_model,
        right_model=right_model,
        left_prediction=_clean_text(left_row.get("prediction")),
        right_prediction=_clean_text(right_row.get("prediction")),
        winner=winner,  # type: ignore[arg-type]
        left_accuracy=_score_int(payload, "left_accuracy"),
        right_accuracy=_score_int(payload, "right_accuracy"),
        left_helpfulness=_score_int(payload, "left_helpfulness"),
        right_helpfulness=_score_int(payload, "right_helpfulness"),
        left_conciseness=_score_int(payload, "left_conciseness"),
        right_conciseness=_score_int(payload, "right_conciseness"),
        rationale=_clean_text(payload.get("rationale")),
        provider=provider,
        judge_model=judge_model,
    )


def summarize_judge_decisions(
    decisions: Sequence[JudgeDecision],
    *,
    left_model: str,
    right_model: str,
    provider: str,
    judge_model: str,
) -> JudgeSummary:
    """Aggregate judge decisions into win rates and score averages."""

    num_examples = len(decisions)
    left_wins = sum(1 for decision in decisions if decision.winner == "left")
    right_wins = sum(1 for decision in decisions if decision.winner == "right")
    ties = sum(1 for decision in decisions if decision.winner == "tie")
    return JudgeSummary(
        left_model=left_model,
        right_model=right_model,
        provider=provider,
        judge_model=judge_model,
        num_examples=num_examples,
        left_wins=left_wins,
        right_wins=right_wins,
        ties=ties,
        left_win_rate=_safe_rate(left_wins, num_examples),
        right_win_rate=_safe_rate(right_wins, num_examples),
        tie_rate=_safe_rate(ties, num_examples),
        average_left_accuracy=_mean(decision.left_accuracy for decision in decisions),
        average_right_accuracy=_mean(decision.right_accuracy for decision in decisions),
        average_left_helpfulness=_mean(decision.left_helpfulness for decision in decisions),
        average_right_helpfulness=_mean(decision.right_helpfulness for decision in decisions),
        average_left_conciseness=_mean(decision.left_conciseness for decision in decisions),
        average_right_conciseness=_mean(decision.right_conciseness for decision in decisions),
    )


def score_metric_bundle(metrics) -> dict[str, int]:
    """Convert project QA metrics into 0-5 judge-style scores."""

    accuracy = round(5 * max(metrics.exact_match, metrics.token_f1, metrics.rouge_l))
    if metrics.hallucination_flag:
        accuracy = max(0, accuracy - 2)
    helpfulness = round(5 * max(metrics.token_f1, metrics.rouge_l))
    if metrics.refusal_flag:
        helpfulness = max(0, helpfulness - 3)
    if metrics.hallucination_flag:
        helpfulness = max(0, helpfulness - 1)
    if metrics.answer_tokens <= 6:
        conciseness = 5
    elif metrics.answer_tokens <= 12:
        conciseness = 4
    elif metrics.answer_tokens <= 24:
        conciseness = 3
    elif metrics.answer_tokens <= 48:
        conciseness = 2
    else:
        conciseness = 1

    return {
        "accuracy": int(max(0, min(5, accuracy))),
        "helpfulness": int(max(0, min(5, helpfulness))),
        "conciseness": int(max(0, min(5, conciseness))),
    }


def explain_heuristic_win(winner_scores: Mapping[str, int], loser_scores: Mapping[str, int]) -> str:
    """Explain which scoring dimension decided a heuristic win."""

    for key in ("accuracy", "helpfulness", "conciseness"):
        if winner_scores[key] > loser_scores[key]:
            return f"higher_{key}"
    return "higher_total_score"


def infer_model_name(rows: Sequence[Mapping[str, Any]], *, fallback: str) -> str:
    """Infer model name from prediction rows."""

    for row in rows:
        model_name = _clean_text(row.get("model"))
        if model_name:
            return model_name
    return fallback


def save_judge_json(result: JudgeResult, output_path: str | Path) -> Path:
    """Save full judge result as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "summary": asdict(result.summary),
        "decisions": [asdict(decision) for decision in result.decisions],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def save_judge_markdown(result: JudgeResult, output_path: str | Path) -> Path:
    """Save a README-ready judge summary."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = result.summary
    lines = [
        "# LLM-as-Judge Preference Summary",
        "",
        f"Provider: `{summary.provider}`; judge model: `{summary.judge_model}`.",
        f"Compared `{summary.left_model}` vs `{summary.right_model}` on {summary.num_examples} examples.",
        "",
        "| Outcome | Count | Rate |",
        "|---|---:|---:|",
        f"| {summary.left_model} wins | {summary.left_wins} | {summary.left_win_rate:.4f} |",
        f"| {summary.right_model} wins | {summary.right_wins} | {summary.right_win_rate:.4f} |",
        f"| Ties | {summary.ties} | {summary.tie_rate:.4f} |",
        "",
        "| Dimension | Left Avg | Right Avg |",
        "|---|---:|---:|",
        f"| Accuracy | {summary.average_left_accuracy:.2f} | {summary.average_right_accuracy:.2f} |",
        f"| Helpfulness | {summary.average_left_helpfulness:.2f} | {summary.average_right_helpfulness:.2f} |",
        f"| Conciseness | {summary.average_left_conciseness:.2f} | {summary.average_right_conciseness:.2f} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI for pairwise judge runs."""

    parser = argparse.ArgumentParser(description="Run pairwise LLM-as-judge preference scoring.")
    parser.add_argument("--evaluation-dir", type=Path, default=Path("artifacts/evaluation/harness_dry_run"))
    parser.add_argument("--left-predictions", type=Path, default=None)
    parser.add_argument("--right-predictions", type=Path, default=None)
    parser.add_argument("--left-slug", default="sft_mock")
    parser.add_argument("--right-slug", default="sft_dpo_mock")
    parser.add_argument("--left-name", default=None)
    parser.add_argument("--right-name", default=None)
    parser.add_argument("--provider", choices=("heuristic", "openai"), default="heuristic")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-output-tokens", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/evaluation/judge_dry_run"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run pairwise judge scoring."""

    args = build_arg_parser().parse_args(argv)
    left_path, right_path = resolve_prediction_paths(
        evaluation_dir=args.evaluation_dir,
        left_predictions=args.left_predictions,
        right_predictions=args.right_predictions,
        left_slug=args.left_slug,
        right_slug=args.right_slug,
    )
    config = JudgeConfig(
        provider=args.provider,
        model=args.model,
        output_dir=args.output_dir,
        limit=args.limit,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
    )
    result = run_judge(
        left_path,
        right_path,
        config=config,
        left_name=args.left_name,
        right_name=args.right_name,
    )
    print(json.dumps(asdict(result.summary), indent=2, sort_keys=True))
    print(f"Wrote judge report to {Path(args.output_dir) / 'judge_report.json'}")
    print(f"Wrote judge summary to {Path(args.output_dir) / 'judge_summary.md'}")
    return 0


def _score_int(payload: Mapping[str, Any], key: str) -> int:
    """Read an integer score and clamp it into the judge range."""

    value = int(payload[key])
    return max(0, min(5, value))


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
