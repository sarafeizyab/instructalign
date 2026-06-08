"""Evaluation harness for Base vs SFT vs SFT+DPO checkpoints.

The harness loads the fixed held-out test split, generates model outputs, scores
them with `evaluation.metrics`, and writes both JSON artifacts and a Markdown
comparison table for the README.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Protocol, Sequence

from evaluation.metrics import (
    AggregateMetrics,
    aggregate_metrics,
    compute_bertscore,
    evaluate_examples,
    save_metric_report,
)


DEFAULT_BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.3"
DEFAULT_TEST_FILE = Path("artifacts/data/sft_final/test.jsonl")
DEFAULT_OUTPUT_DIR = Path("artifacts/evaluation")


@dataclass(frozen=True)
class EvaluationExample:
    """One held-out QA prompt and its scoring references."""

    id: str
    prompt: str
    question: str
    reference: str
    target_output: str
    support: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class GenerationConfig:
    """Text generation settings shared by evaluated checkpoints."""

    max_new_tokens: int = 96
    temperature: float = 0.0
    top_p: float = 0.9
    do_sample: bool = False
    repetition_penalty: float = 1.05


@dataclass(frozen=True)
class ModelSpec:
    """A base model or LoRA-adapter checkpoint to evaluate."""

    name: str
    model_name_or_path: str = DEFAULT_BASE_MODEL
    adapter_path: Path | None = None
    kind: Literal["base", "adapter", "mock"] = "base"
    mock_strategy: Literal["reference", "target_output", "distractor", "refusal"] | None = None


@dataclass(frozen=True)
class HarnessConfig:
    """Full evaluation harness configuration."""

    test_file: Path = DEFAULT_TEST_FILE
    output_dir: Path = DEFAULT_OUTPUT_DIR
    limit: int | None = None
    include_bertscore: bool = False
    generation: GenerationConfig = GenerationConfig()
    model_specs: tuple[ModelSpec, ...] = ()
    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    compute_dtype: Literal["float16", "bfloat16", "float32"] = "bfloat16"
    use_double_quant: bool = True
    device_map: str = "auto"
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True


@dataclass(frozen=True)
class ModelEvaluationResult:
    """Artifacts and aggregate metrics for one evaluated model."""

    model_name: str
    predictions_path: str
    metric_report_path: str
    aggregate: AggregateMetrics


class TextGenerator(Protocol):
    """Shared interface for real and dry-run generators."""

    def generate(self, example: EvaluationExample) -> str:
        """Generate one answer for an evaluation example."""


class MockGenerator:
    """Deterministic local generator used for harness dry-runs."""

    def __init__(self, strategy: str) -> None:
        self.strategy = strategy

    def generate(self, example: EvaluationExample) -> str:
        """Return a deterministic pseudo-prediction."""

        if self.strategy == "reference":
            return example.reference
        if self.strategy == "target_output":
            return example.target_output
        if self.strategy == "distractor":
            distractors = example.metadata.get("distractors", [])
            if distractors:
                return str(distractors[0])
            return "unknown"
        if self.strategy == "refusal":
            return "I don't know."
        raise ValueError(f"Unsupported mock strategy: {self.strategy}")


class TransformersGenerator:
    """Generate answers with a HuggingFace causal LM and optional LoRA adapter."""

    def __init__(
        self,
        model_spec: ModelSpec,
        *,
        harness_config: HarnessConfig,
    ) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Model evaluation requires training/generation dependencies. Install with "
                "`pip install -r requirements-train.txt` in a Python 3.11 GPU environment."
            ) from error

        self._torch = torch
        self._generation_config = harness_config.generation
        self._tokenizer = AutoTokenizer.from_pretrained(
            model_spec.model_name_or_path,
            use_fast=harness_config.use_fast_tokenizer,
            trust_remote_code=harness_config.trust_remote_code,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._tokenizer.padding_side = "left"

        base_model = AutoModelForCausalLM.from_pretrained(
            model_spec.model_name_or_path,
            **build_model_init_kwargs(harness_config, torch),
        )
        if model_spec.adapter_path is not None:
            if not Path(model_spec.adapter_path).exists():
                raise FileNotFoundError(f"Adapter path does not exist: {model_spec.adapter_path}")
            self._model = PeftModel.from_pretrained(base_model, str(model_spec.adapter_path))
        else:
            self._model = base_model
        self._model.eval()

    def generate(self, example: EvaluationExample) -> str:
        """Generate one answer from the model."""

        input_device = next(self._model.parameters()).device
        encoded_prompt = self._tokenizer(example.prompt, return_tensors="pt").to(input_device)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self._generation_config.max_new_tokens,
            "do_sample": self._generation_config.do_sample,
            "repetition_penalty": self._generation_config.repetition_penalty,
            "pad_token_id": self._tokenizer.eos_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if self._generation_config.do_sample:
            generation_kwargs["temperature"] = self._generation_config.temperature
            generation_kwargs["top_p"] = self._generation_config.top_p

        with self._torch.inference_mode():
            generated_ids = self._model.generate(**encoded_prompt, **generation_kwargs)

        completion_ids = generated_ids[0, encoded_prompt["input_ids"].shape[-1] :]
        completion = self._tokenizer.decode(completion_ids, skip_special_tokens=True)
        return clean_generation(completion)


def run_harness(config: HarnessConfig) -> list[ModelEvaluationResult]:
    """Run generation and scoring for every configured model spec."""

    validate_harness_config(config)
    examples = load_evaluation_examples(config.test_file, limit=config.limit)
    if not examples:
        raise ValueError(f"No evaluation examples loaded from {config.test_file}")

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[ModelEvaluationResult] = []

    for model_spec in config.model_specs:
        predictions = generate_predictions(model_spec, examples, config=config)
        predictions_path = output_dir / f"predictions_{slugify(model_spec.name)}.jsonl"
        write_jsonl(predictions_path, predictions)

        per_example_metrics = evaluate_examples(predictions)
        bertscore_f1 = None
        if config.include_bertscore:
            bertscore = compute_bertscore(
                [row["prediction"] for row in predictions],
                [row["reference"] for row in predictions],
            )
            bertscore_f1 = bertscore["bertscore_f1"]

        aggregate = aggregate_metrics(per_example_metrics, bertscore_f1=bertscore_f1)
        metric_report_path = output_dir / f"metrics_{slugify(model_spec.name)}.json"
        save_metric_report(per_example_metrics, aggregate, metric_report_path)

        results.append(
            ModelEvaluationResult(
                model_name=model_spec.name,
                predictions_path=str(predictions_path),
                metric_report_path=str(metric_report_path),
                aggregate=aggregate,
            )
        )

    save_results_json(results, output_dir / "results.json")
    save_markdown_table(results, output_dir / "comparison_table.md")
    return results


def generate_predictions(
    model_spec: ModelSpec,
    examples: Sequence[EvaluationExample],
    *,
    config: HarnessConfig,
) -> list[dict[str, Any]]:
    """Generate predictions for one model spec."""

    generator = create_generator(model_spec, config=config)
    predictions: list[dict[str, Any]] = []

    for example in examples:
        prediction = generator.generate(example)
        predictions.append(
            {
                "id": example.id,
                "model": model_spec.name,
                "prediction": prediction,
                "reference": example.reference,
                "target_output": example.target_output,
                "support": example.support,
                "question": example.question,
                "prompt": example.prompt,
                "metadata": example.metadata,
            }
        )

    return predictions


def create_generator(model_spec: ModelSpec, *, config: HarnessConfig) -> TextGenerator:
    """Create a real or mock generator for one model spec."""

    if model_spec.kind == "mock":
        if not model_spec.mock_strategy:
            raise ValueError(f"Mock model {model_spec.name} needs a mock_strategy")
        return MockGenerator(model_spec.mock_strategy)

    return TransformersGenerator(model_spec, harness_config=config)


def load_evaluation_examples(path: str | Path, *, limit: int | None = None) -> list[EvaluationExample]:
    """Load held-out SFT records and convert them into evaluation examples."""

    raw_records = read_jsonl(path)
    selected_records = raw_records if limit is None else raw_records[:limit]
    return [record_to_evaluation_example(record) for record in selected_records]


def record_to_evaluation_example(record: Mapping[str, Any]) -> EvaluationExample:
    """Convert Alpaca/ChatML SFT records into harness examples."""

    record_id = str(record.get("id", "unknown"))
    metadata = dict(record.get("metadata", {}))
    if "instruction" in record and "input" in record:
        prompt = build_alpaca_prompt(record)
        prompt_input = _clean_text(record["input"])
        question = extract_question(prompt_input)
        support = extract_context(prompt_input)
        target_output = _clean_text(record["output"])
    elif "messages" in record:
        prompt = render_chatml_prompt(record["messages"])
        question = extract_question(prompt)
        support = extract_context(prompt)
        target_output = extract_assistant_message(record["messages"])
    else:
        raise ValueError(f"Unsupported evaluation record schema for {record_id}")

    reference = _clean_text(metadata.get("correct_answer")) or split_short_answer(target_output)
    if not reference:
        raise ValueError(f"Missing reference answer for {record_id}")

    return EvaluationExample(
        id=record_id,
        prompt=prompt,
        question=question,
        reference=reference,
        target_output=target_output,
        support=support,
        metadata=metadata,
    )


def build_default_model_specs(
    *,
    base_model: str,
    sft_adapter: Path,
    dpo_adapter: Path,
) -> tuple[ModelSpec, ...]:
    """Return the real Base/SFT/SFT+DPO comparison specs."""

    return (
        ModelSpec(name="Base", model_name_or_path=base_model, kind="base"),
        ModelSpec(name="SFT (QLoRA)", model_name_or_path=base_model, adapter_path=sft_adapter, kind="adapter"),
        ModelSpec(name="SFT + DPO", model_name_or_path=base_model, adapter_path=dpo_adapter, kind="adapter"),
    )


def build_dry_run_model_specs() -> tuple[ModelSpec, ...]:
    """Return deterministic mock specs that exercise the harness locally."""

    return (
        ModelSpec(name="Base Mock", kind="mock", mock_strategy="distractor"),
        ModelSpec(name="SFT Mock", kind="mock", mock_strategy="target_output"),
        ModelSpec(name="SFT + DPO Mock", kind="mock", mock_strategy="reference"),
    )


def build_model_init_kwargs(config: HarnessConfig, torch_module) -> dict[str, Any]:
    """Build model loading kwargs for base and adapter evaluation."""

    kwargs: dict[str, Any] = {
        "trust_remote_code": config.trust_remote_code,
        "device_map": config.device_map,
    }
    if config.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.quant_type,
            bnb_4bit_compute_dtype=_torch_dtype(config.compute_dtype, torch_module),
            bnb_4bit_use_double_quant=config.use_double_quant,
        )
    else:
        kwargs["torch_dtype"] = _torch_dtype(config.compute_dtype, torch_module)

    return kwargs


def validate_harness_config(config: HarnessConfig) -> None:
    """Validate file paths and generation settings before evaluation starts."""

    if not Path(config.test_file).exists():
        raise FileNotFoundError(f"test_file does not exist: {config.test_file}")
    if config.limit is not None and config.limit <= 0:
        raise ValueError("limit must be positive when provided")
    if config.generation.max_new_tokens <= 0:
        raise ValueError("generation.max_new_tokens must be positive")
    if config.generation.temperature < 0:
        raise ValueError("generation.temperature must be non-negative")
    if not 0 < config.generation.top_p <= 1:
        raise ValueError("generation.top_p must be in (0, 1]")
    if config.generation.repetition_penalty <= 0:
        raise ValueError("generation.repetition_penalty must be positive")

    for model_spec in config.model_specs:
        if model_spec.kind == "adapter":
            if model_spec.adapter_path is None:
                raise ValueError(f"Adapter model {model_spec.name} is missing adapter_path")
            if not Path(model_spec.adapter_path).exists():
                raise FileNotFoundError(
                    f"Adapter path for {model_spec.name} does not exist: {model_spec.adapter_path}"
                )


def save_results_json(results: Sequence[ModelEvaluationResult], output_path: str | Path) -> Path:
    """Save aggregate results for all models."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "model_name": result.model_name,
            "predictions_path": result.predictions_path,
            "metric_report_path": result.metric_report_path,
            "aggregate": asdict(result.aggregate),
        }
        for result in results
    ]
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def save_markdown_table(results: Sequence[ModelEvaluationResult], output_path: str | Path) -> Path:
    """Save a README-ready model comparison table."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "| Model | Exact Match | Token F1 | ROUGE-L | Hallucination↓ | Refusal↓ | Avg Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        metrics = result.aggregate
        lines.append(
            "| "
            f"{result.model_name} | "
            f"{metrics.exact_match:.4f} | "
            f"{metrics.token_f1:.4f} | "
            f"{metrics.rouge_l:.4f} | "
            f"{metrics.hallucination_rate:.4f} | "
            f"{metrics.refusal_rate:.4f} | "
            f"{metrics.average_answer_tokens:.2f} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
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
    """Create the command-line interface for the evaluation harness."""

    parser = argparse.ArgumentParser(description="Evaluate Base vs SFT vs SFT+DPO checkpoints.")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--include-bertscore", action="store_true")
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--sft-adapter", type=Path, default=Path("artifacts/models/mistral_sft_lora"))
    parser.add_argument("--dpo-adapter", type=Path, default=Path("artifacts/models/mistral_sft_dpo_lora"))
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--do-sample", action="store_true")
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-4bit", action="store_false", dest="load_in_4bit")
    parser.add_argument("--quant-type", choices=("nf4", "fp4"), default="nf4")
    parser.add_argument("--compute-dtype", choices=("float16", "bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the evaluation harness."""

    args = build_arg_parser().parse_args(argv)
    generation_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=args.do_sample,
        repetition_penalty=args.repetition_penalty,
    )
    model_specs = (
        build_dry_run_model_specs()
        if args.dry_run
        else build_default_model_specs(
            base_model=args.base_model,
            sft_adapter=args.sft_adapter,
            dpo_adapter=args.dpo_adapter,
        )
    )
    config = HarnessConfig(
        test_file=args.test_file,
        output_dir=args.output_dir,
        limit=args.limit,
        include_bertscore=args.include_bertscore,
        generation=generation_config,
        model_specs=model_specs,
        load_in_4bit=args.load_in_4bit,
        quant_type=args.quant_type,
        compute_dtype=args.compute_dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    results = run_harness(config)

    for result in results:
        print(f"{result.model_name}: {asdict(result.aggregate)}")
    print(f"Wrote comparison table to {Path(args.output_dir) / 'comparison_table.md'}")
    return 0


def build_alpaca_prompt(record: Mapping[str, Any]) -> str:
    """Render an Alpaca SFT record as a completion prompt."""

    return (
        "### Instruction:\n"
        f"{_clean_text(record['instruction'])}\n\n"
        "### Input:\n"
        f"{_clean_text(record['input'])}\n\n"
        "### Response:\n"
    )


def render_chatml_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    """Render non-assistant messages into a simple ChatML prompt."""

    parts: list[str] = []
    for message in messages:
        role = _clean_text(message.get("role"))
        content = _clean_text(message.get("content"))
        if role == "assistant":
            continue
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>")
    parts.append("<|im_start|>assistant\n")
    return "\n".join(parts)


def extract_assistant_message(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return the final assistant message content from ChatML records."""

    for message in reversed(messages):
        if message.get("role") == "assistant":
            return _clean_text(message.get("content"))
    return ""


def extract_question(text: Any) -> str:
    """Extract text after the final `Question:` marker."""

    cleaned_text = _clean_text(text)
    match = re.search(r"Question:\s*(.+?)\s*$", cleaned_text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return cleaned_text


def extract_context(text: Any) -> str:
    """Extract context text between `Context:` and `Question:` markers."""

    cleaned_text = _clean_text(text)
    match = re.search(r"Context:\s*(.+?)\s+Question:", cleaned_text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""


def split_short_answer(output: Any) -> str:
    """Extract a canonical short answer from an SFT target output."""

    output_text = _clean_text(output)
    if "—" in output_text:
        return output_text.split("—", 1)[0].strip()
    if "-" in output_text:
        return output_text.split("-", 1)[0].strip()
    return output_text


def clean_generation(text: Any) -> str:
    """Trim common prompt echoes and stop markers from generated text."""

    cleaned_text = _clean_text(text)
    for stop_marker in ("### Instruction:", "### Input:", "### Response:", "<|im_end|>", "<|im_start|>"):
        if stop_marker in cleaned_text:
            cleaned_text = cleaned_text.split(stop_marker, 1)[0].strip()
    return cleaned_text


def slugify(text: str) -> str:
    """Create a filesystem-safe model name."""

    slug = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower()).strip("_")
    return slug or "model"


def _torch_dtype(dtype_name: str, torch_module):
    """Map config strings to torch dtype objects."""

    if dtype_name == "bfloat16":
        return torch_module.bfloat16
    if dtype_name == "float16":
        return torch_module.float16
    if dtype_name == "float32":
        return torch_module.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


if __name__ == "__main__":
    raise SystemExit(main())
