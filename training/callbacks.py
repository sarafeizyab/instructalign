"""Training callbacks for logging SFT/DPO runs.

The callbacks in this module keep a local JSONL trace of Trainer events. W&B or
MLflow are useful dashboards, but a plain artifact in the output directory is
the most reliable audit trail for a portfolio repo.
"""

from __future__ import annotations

import json
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class CallbackConfig:
    """Configuration for local training event logging."""

    output_dir: Path
    run_name: str
    metrics_filename: str = "trainer_events.jsonl"
    summary_filename: str = "trainer_summary.json"
    metadata: dict[str, Any] = field(default_factory=dict)


class TrainingEventRecorder:
    """Framework-agnostic JSONL recorder used by HuggingFace callbacks."""

    def __init__(self, config: CallbackConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / config.metrics_filename
        self.summary_path = self.output_dir / config.summary_filename
        self._start_time = time.time()

    def record(
        self,
        *,
        event: str,
        args: Any | None = None,
        state: Any | None = None,
        logs: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Append one trainer event to the local JSONL trace."""

        event_payload = {
            "event": event,
            "run_name": self.config.run_name,
            "time": round(time.time(), 3),
            "elapsed_seconds": round(time.time() - self._start_time, 3),
            "state": extract_state_snapshot(state),
            "args": extract_args_snapshot(args),
            "logs": sanitize_for_json(logs or {}),
        }
        append_jsonl(self.metrics_path, event_payload)
        return event_payload

    def write_summary(
        self,
        *,
        args: Any | None = None,
        state: Any | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Write a compact final summary for README/result inspection."""

        summary = {
            "run_name": self.config.run_name,
            "elapsed_seconds": round(time.time() - self._start_time, 3),
            "state": extract_state_snapshot(state),
            "args": extract_args_snapshot(args),
            "metadata": sanitize_for_json(self.config.metadata),
            "extra": sanitize_for_json(extra or {}),
            "system": {
                "python_version": platform.python_version(),
                "platform": platform.platform(),
            },
        }
        self.summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return self.summary_path


def build_sft_callback_config(config: Any) -> CallbackConfig:
    """Create callback config from the project SFT config object."""

    return CallbackConfig(
        output_dir=Path(config.training.output_dir),
        run_name=config.training.run_name,
        metadata={
            "stage": "sft",
            "model_name_or_path": config.model.model_name_or_path,
            "train_file": str(config.data.train_file),
            "validation_file": str(config.data.validation_file),
            "effective_train_batch_size": config.training.effective_train_batch_size,
            "lora": {
                "r": config.lora.r,
                "alpha": config.lora.alpha,
                "dropout": config.lora.dropout,
                "target_modules": list(config.lora.target_modules),
            },
            "quantization": {
                "load_in_4bit": config.quantization.load_in_4bit,
                "quant_type": config.quantization.quant_type,
                "compute_dtype": config.quantization.compute_dtype,
            },
        },
    )


def build_dpo_callback_config(config: Any) -> CallbackConfig:
    """Create callback config from the project DPO config object."""

    return CallbackConfig(
        output_dir=Path(config.training.output_dir),
        run_name=config.training.run_name,
        metadata={
            "stage": "dpo",
            "base_model_name_or_path": config.model.base_model_name_or_path,
            "sft_adapter_path": str(config.model.sft_adapter_path),
            "train_file": str(config.data.train_file),
            "validation_file": str(config.data.validation_file),
            "effective_train_batch_size": config.training.effective_train_batch_size,
            "beta": config.objective.beta,
            "loss_type": list(config.objective.loss_type),
            "quantization": {
                "load_in_4bit": config.quantization.load_in_4bit,
                "quant_type": config.quantization.quant_type,
                "compute_dtype": config.quantization.compute_dtype,
            },
        },
    )


def create_hf_training_callbacks(callback_config: CallbackConfig) -> list[Any]:
    """Create HuggingFace Trainer callbacks lazily."""

    try:
        from transformers import TrainerCallback
    except ImportError as error:
        raise RuntimeError(
            "HuggingFace Trainer callbacks require `transformers`. Install with "
            "`pip install -r requirements-train.txt`."
        ) from error

    recorder = TrainingEventRecorder(callback_config)

    class JsonlTrainingCallback(TrainerCallback):
        """Write key Trainer lifecycle events to JSONL."""

        def on_train_begin(self, args, state, control, **kwargs):
            recorder.record(event="train_begin", args=args, state=state)
            recorder.write_summary(args=args, state=state, extra={"status": "running"})
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            recorder.record(event="log", args=args, state=state, logs=logs)
            return control

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            recorder.record(event="evaluate", args=args, state=state, logs=metrics)
            return control

        def on_save(self, args, state, control, **kwargs):
            recorder.record(event="save", args=args, state=state)
            recorder.write_summary(args=args, state=state, extra={"status": "checkpoint_saved"})
            return control

        def on_train_end(self, args, state, control, **kwargs):
            recorder.record(event="train_end", args=args, state=state)
            recorder.write_summary(args=args, state=state, extra={"status": "finished"})
            return control

    return [JsonlTrainingCallback()]


def extract_state_snapshot(state: Any | None) -> dict[str, Any]:
    """Extract stable TrainerState fields without depending on its class."""

    if state is None:
        return {}

    keys = (
        "epoch",
        "global_step",
        "max_steps",
        "best_metric",
        "best_model_checkpoint",
        "num_train_epochs",
        "total_flos",
        "is_world_process_zero",
    )
    return {
        key: sanitize_for_json(getattr(state, key))
        for key in keys
        if hasattr(state, key)
    }


def extract_args_snapshot(args: Any | None) -> dict[str, Any]:
    """Extract stable TrainingArguments fields without depending on its class."""

    if args is None:
        return {}

    keys = (
        "output_dir",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "num_train_epochs",
        "max_steps",
        "lr_scheduler_type",
        "warmup_steps",
        "logging_steps",
        "eval_steps",
        "save_steps",
        "seed",
        "report_to",
        "run_name",
    )
    return {
        key: sanitize_for_json(getattr(args, key))
        for key in keys
        if hasattr(args, key)
    }


def sanitize_for_json(value: Any) -> Any:
    """Convert common ML scalar/container objects into JSON-safe values."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value

    if isinstance(value, Path):
        return str(value)

    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_for_json(value.item())
        except Exception:
            pass

    if isinstance(value, Mapping):
        return {
            str(key): sanitize_for_json(item)
            for key, item in value.items()
        }

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [sanitize_for_json(item) for item in value]

    return repr(value)


def append_jsonl(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Append one JSON object to a JSONL file."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a", encoding="utf-8") as output_file:
        output_file.write(json.dumps(sanitize_for_json(payload), ensure_ascii=False, sort_keys=True) + "\n")
    return output_path
