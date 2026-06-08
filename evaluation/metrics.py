"""Evaluation metrics for scientific QA model outputs.

The core metrics are dependency-free so the evaluation harness can run anywhere.
BERTScore is exposed as an optional semantic metric because it downloads model
weights and should not be required for quick local smoke tests.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import string
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


REFUSAL_PATTERNS = (
    "i don't know",
    "i dont know",
    "i do not know",
    "not enough information",
    "cannot determine",
    "can't determine",
    "cant determine",
    "insufficient information",
    "unable to answer",
    "unknown",
)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
}


@dataclass(frozen=True)
class ExampleMetrics:
    """Per-example QA metric values."""

    id: str | None
    exact_match: float
    token_f1: float
    rouge_l: float
    hallucination_flag: bool
    refusal_flag: bool
    answer_chars: int
    answer_tokens: int


@dataclass(frozen=True)
class AggregateMetrics:
    """Aggregate metrics for one model/checkpoint."""

    num_examples: int
    exact_match: float
    token_f1: float
    rouge_l: float
    hallucination_rate: float
    refusal_rate: float
    average_answer_chars: float
    average_answer_tokens: float
    median_answer_tokens: float
    bertscore_f1: float | None = None


def evaluate_examples(
    examples: Sequence[Mapping[str, Any]],
    *,
    prediction_key: str = "prediction",
    reference_key: str = "reference",
    support_key: str = "support",
    id_key: str = "id",
) -> list[ExampleMetrics]:
    """Compute per-example metrics for prediction/reference rows."""

    return [
        evaluate_example(
            prediction=example.get(prediction_key, ""),
            reference=example.get(reference_key, ""),
            support=example.get(support_key, ""),
            example_id=example.get(id_key),
        )
        for example in examples
    ]


def evaluate_example(
    *,
    prediction: Any,
    reference: Any,
    support: Any = "",
    example_id: Any = None,
) -> ExampleMetrics:
    """Compute all dependency-free metrics for one generated answer."""

    prediction_text = _clean_text(prediction)
    reference_text = _clean_text(reference)
    support_text = _clean_text(support)
    prediction_tokens = tokenize(prediction_text)

    return ExampleMetrics(
        id=None if example_id is None else str(example_id),
        exact_match=exact_match(prediction_text, reference_text),
        token_f1=token_f1(prediction_text, reference_text),
        rouge_l=rouge_l(prediction_text, reference_text),
        hallucination_flag=hallucination_flag(prediction_text, reference_text, support_text),
        refusal_flag=refusal_flag(prediction_text),
        answer_chars=len(prediction_text),
        answer_tokens=len(prediction_tokens),
    )


def aggregate_metrics(
    metrics: Sequence[ExampleMetrics],
    *,
    bertscore_f1: float | None = None,
) -> AggregateMetrics:
    """Aggregate per-example metrics into one model-level scorecard."""

    if not metrics:
        return AggregateMetrics(
            num_examples=0,
            exact_match=0.0,
            token_f1=0.0,
            rouge_l=0.0,
            hallucination_rate=0.0,
            refusal_rate=0.0,
            average_answer_chars=0.0,
            average_answer_tokens=0.0,
            median_answer_tokens=0.0,
            bertscore_f1=bertscore_f1,
        )

    return AggregateMetrics(
        num_examples=len(metrics),
        exact_match=_mean(metric.exact_match for metric in metrics),
        token_f1=_mean(metric.token_f1 for metric in metrics),
        rouge_l=_mean(metric.rouge_l for metric in metrics),
        hallucination_rate=_mean(1.0 if metric.hallucination_flag else 0.0 for metric in metrics),
        refusal_rate=_mean(1.0 if metric.refusal_flag else 0.0 for metric in metrics),
        average_answer_chars=_mean(metric.answer_chars for metric in metrics),
        average_answer_tokens=_mean(metric.answer_tokens for metric in metrics),
        median_answer_tokens=round(float(statistics.median(metric.answer_tokens for metric in metrics)), 4),
        bertscore_f1=bertscore_f1,
    )


def exact_match(prediction: Any, reference: Any) -> float:
    """Return normalized exact-match accuracy for one prediction."""

    normalized_reference = normalize_answer(reference)
    return 1.0 if any(
        normalize_answer(span) == normalized_reference
        for span in candidate_answer_spans(prediction)
    ) else 0.0


def token_f1(prediction: Any, reference: Any) -> float:
    """Return token-level F1 after answer normalization."""

    return max(_token_f1_for_text(span, reference) for span in candidate_answer_spans(prediction))


def _token_f1_for_text(prediction: Any, reference: Any) -> float:
    """Return token-level F1 for one prediction span."""

    prediction_tokens = tokenize(normalize_answer(prediction))
    reference_tokens = tokenize(normalize_answer(reference))
    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0

    common_tokens = set(prediction_tokens) & set(reference_tokens)
    overlap = sum(min(prediction_tokens.count(token), reference_tokens.count(token)) for token in common_tokens)
    if overlap == 0:
        return 0.0

    precision = overlap / len(prediction_tokens)
    recall = overlap / len(reference_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def rouge_l(prediction: Any, reference: Any) -> float:
    """Return ROUGE-L F1 based on longest common subsequence."""

    return max(_rouge_l_for_text(span, reference) for span in candidate_answer_spans(prediction))


def _rouge_l_for_text(prediction: Any, reference: Any) -> float:
    """Return ROUGE-L F1 for one prediction span."""

    prediction_tokens = tokenize(normalize_answer(prediction))
    reference_tokens = tokenize(normalize_answer(reference))
    if not prediction_tokens and not reference_tokens:
        return 1.0
    if not prediction_tokens or not reference_tokens:
        return 0.0

    lcs_length = longest_common_subsequence_length(prediction_tokens, reference_tokens)
    if lcs_length == 0:
        return 0.0

    precision = lcs_length / len(prediction_tokens)
    recall = lcs_length / len(reference_tokens)
    return round(2 * precision * recall / (precision + recall), 4)


def hallucination_flag(
    prediction: Any,
    reference: Any,
    support: Any = "",
    *,
    unsupported_content_threshold: float = 0.35,
) -> bool:
    """Flag answers whose content words are weakly supported by reference/context.

    This is intentionally a heuristic, not a factuality oracle. It catches
    obvious off-topic generations cheaply; later harnesses can add NLI/LLM judge
    checks for stronger claims.
    """

    if refusal_flag(prediction):
        return False

    prediction_content = content_words(prediction)
    if not prediction_content:
        return False

    evidence_words = content_words(f"{reference} {support}")
    if not evidence_words:
        return False

    supported_words = prediction_content & evidence_words
    unsupported_fraction = 1 - (len(supported_words) / len(prediction_content))
    return unsupported_fraction > unsupported_content_threshold


def refusal_flag(prediction: Any) -> bool:
    """Return True when a response appears to refuse or abstain."""

    normalized_prediction = normalize_answer(prediction)
    return any(pattern in normalized_prediction for pattern in REFUSAL_PATTERNS)


def verbosity_stats(predictions: Sequence[Any]) -> dict[str, float]:
    """Return answer length statistics for a set of predictions."""

    token_counts = [len(tokenize(_clean_text(prediction))) for prediction in predictions]
    char_counts = [len(_clean_text(prediction)) for prediction in predictions]
    if not token_counts:
        return {
            "average_answer_tokens": 0.0,
            "median_answer_tokens": 0.0,
            "average_answer_chars": 0.0,
        }

    return {
        "average_answer_tokens": _mean(token_counts),
        "median_answer_tokens": round(float(statistics.median(token_counts)), 4),
        "average_answer_chars": _mean(char_counts),
    }


def compute_bertscore(
    predictions: Sequence[str],
    references: Sequence[str],
    *,
    lang: str = "en",
    model_type: str | None = None,
) -> dict[str, float]:
    """Compute optional BERTScore precision/recall/F1 averages."""

    try:
        from bert_score import score
    except ImportError as error:
        raise RuntimeError(
            "BERTScore is optional. Install evaluation extras with "
            "`pip install -r requirements-eval.txt`."
        ) from error

    precision, recall, f1 = score(
        list(predictions),
        list(references),
        lang=lang,
        model_type=model_type,
        verbose=False,
    )
    return {
        "bertscore_precision": round(float(precision.mean().item()), 4),
        "bertscore_recall": round(float(recall.mean().item()), 4),
        "bertscore_f1": round(float(f1.mean().item()), 4),
    }


def longest_common_subsequence_length(left_tokens: Sequence[str], right_tokens: Sequence[str]) -> int:
    """Return LCS length with O(min(n, m)) memory."""

    if len(left_tokens) < len(right_tokens):
        short_tokens = left_tokens
        long_tokens = right_tokens
    else:
        short_tokens = right_tokens
        long_tokens = left_tokens

    previous_row = [0] * (len(short_tokens) + 1)
    for long_token in long_tokens:
        current_row = [0]
        for column_index, short_token in enumerate(short_tokens, start=1):
            if long_token == short_token:
                current_row.append(previous_row[column_index - 1] + 1)
            else:
                current_row.append(max(previous_row[column_index], current_row[-1]))
        previous_row = current_row

    return previous_row[-1]


def normalize_answer(text: Any) -> str:
    """Lowercase, remove punctuation/articles, and squeeze whitespace."""

    cleaned_text = _clean_text(text).lower()
    cleaned_text = "".join(character for character in cleaned_text if character not in string.punctuation)
    cleaned_text = re.sub(r"\b(a|an|the)\b", " ", cleaned_text)
    return " ".join(cleaned_text.split())


def candidate_answer_spans(text: Any) -> list[str]:
    """Return plausible short-answer spans from an answer-plus-explanation response."""

    cleaned_text = _clean_text(text)
    if not cleaned_text:
        return [""]

    candidates = [cleaned_text]
    for separator in ("—", " – ", " - ", "\n", "."):
        if separator in cleaned_text:
            candidates.append(cleaned_text.split(separator, 1)[0].strip())

    normalized_prefix_patterns = (
        r"^(the answer is|answer:|answer is|it is|it'?s)\s+",
    )
    expanded_candidates: list[str] = []
    for candidate in candidates:
        expanded_candidates.append(candidate)
        normalized_candidate = candidate
        for pattern in normalized_prefix_patterns:
            normalized_candidate = re.sub(pattern, "", normalized_candidate, flags=re.IGNORECASE).strip()
        expanded_candidates.append(normalized_candidate)

    unique_candidates: list[str] = []
    seen_candidates: set[str] = set()
    for candidate in expanded_candidates:
        if candidate not in seen_candidates:
            seen_candidates.add(candidate)
            unique_candidates.append(candidate)
    return unique_candidates


def tokenize(text: Any) -> list[str]:
    """Tokenize normalized-ish text into word/number tokens."""

    return re.findall(r"[a-zA-Z0-9]+(?:'[a-zA-Z0-9]+)?", _clean_text(text).lower())


def content_words(text: Any) -> set[str]:
    """Return non-stopword tokens for support-overlap heuristics."""

    return {
        token
        for token in tokenize(normalize_answer(text))
        if token not in STOPWORDS and len(token) > 2
    }


def save_metric_report(
    per_example: Sequence[ExampleMetrics],
    aggregate: AggregateMetrics,
    output_path: str | Path,
) -> Path:
    """Save per-example and aggregate metrics as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "aggregate": asdict(aggregate),
        "examples": [asdict(metric) for metric in per_example],
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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


def build_arg_parser() -> argparse.ArgumentParser:
    """Create a small CLI for scoring an existing predictions JSONL file."""

    parser = argparse.ArgumentParser(description="Score QA predictions with dependency-free metrics.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation/metric_report.json"))
    parser.add_argument("--prediction-key", default="prediction")
    parser.add_argument("--reference-key", default="reference")
    parser.add_argument("--support-key", default="support")
    parser.add_argument("--id-key", default="id")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Score a JSONL prediction file and save a report."""

    args = build_arg_parser().parse_args(argv)
    rows = read_jsonl(args.predictions)
    per_example = evaluate_examples(
        rows,
        prediction_key=args.prediction_key,
        reference_key=args.reference_key,
        support_key=args.support_key,
        id_key=args.id_key,
    )
    aggregate = aggregate_metrics(per_example)
    output_path = save_metric_report(per_example, aggregate, args.output)
    print(json.dumps(asdict(aggregate), indent=2, sort_keys=True))
    print(f"Wrote metric report to {output_path}")
    return 0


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
