"""Configuration objects for QLoRA supervised fine-tuning (SFT).

This file deliberately contains no GPU training code. It defines the knobs that
matter for fine-tuning and validates them before an expensive run starts.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence, get_args, get_origin, get_type_hints


ComputeDType = Literal["float16", "bfloat16", "float32"]
SchedulerName = Literal["linear", "cosine", "constant", "constant_with_warmup"]
OptimizerName = Literal["paged_adamw_8bit", "paged_adamw_32bit", "adamw_torch"]
ReportTarget = Literal["none", "wandb", "mlflow", "tensorboard"]


@dataclass(frozen=True)
class ModelConfig:
    """Base model and tokenizer choices."""

    model_name_or_path: str = "mistralai/Mistral-7B-Instruct-v0.3"
    tokenizer_name_or_path: str | None = None
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True


@dataclass(frozen=True)
class QuantizationConfig:
    """4-bit QLoRA loading settings."""

    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    compute_dtype: ComputeDType = "bfloat16"
    use_double_quant: bool = True


@dataclass(frozen=True)
class LoRAAdapterConfig:
    """Low-rank adapter hyperparameters."""

    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass(frozen=True)
class SFTDataConfig:
    """Paths and sequence settings for SFT data."""

    train_file: Path = Path("artifacts/data/sft_final/train.jsonl")
    validation_file: Path = Path("artifacts/data/sft_final/validation.jsonl")
    text_template: Literal["alpaca", "chatml"] = "alpaca"
    max_seq_length: int = 512
    packing: bool = False
    append_eos_token: bool = True


@dataclass(frozen=True)
class SFTTrainingConfig:
    """Trainer hyperparameters for a single-GPU QLoRA run."""

    output_dir: Path = Path("artifacts/models/mistral_sft_lora")
    num_train_epochs: float = 3.0
    learning_rate: float = 2e-4
    lr_scheduler_type: SchedulerName = "cosine"
    warmup_steps: int = 100
    per_device_train_batch_size: int = 4
    per_device_eval_batch_size: int = 4
    gradient_accumulation_steps: int = 4
    gradient_checkpointing: bool = True
    max_grad_norm: float = 0.3
    weight_decay: float = 0.0
    optim: OptimizerName = "paged_adamw_8bit"
    logging_steps: int = 10
    eval_steps: int = 100
    save_steps: int = 250
    save_total_limit: int = 3
    seed: int = 42
    report_to: ReportTarget = "none"
    wandb_project: str = "instructalign"
    run_name: str = "mistral-7b-sciq-qlora-sft"

    @property
    def effective_train_batch_size(self) -> int:
        """Return the batch size after gradient accumulation."""

        return self.per_device_train_batch_size * self.gradient_accumulation_steps


@dataclass(frozen=True)
class SFTConfig:
    """Full SFT configuration bundle."""

    model: ModelConfig = ModelConfig()
    quantization: QuantizationConfig = QuantizationConfig()
    lora: LoRAAdapterConfig = LoRAAdapterConfig()
    data: SFTDataConfig = SFTDataConfig()
    training: SFTTrainingConfig = SFTTrainingConfig()

    def validate(self, *, require_data_files: bool = False) -> None:
        """Validate config ranges and optionally require local data files."""

        validate_sft_config(self, require_data_files=require_data_files)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return _json_ready(asdict(self))


def default_sft_config() -> SFTConfig:
    """Return the recommended Day 4 starting config."""

    return SFTConfig()


def validate_sft_config(config: SFTConfig, *, require_data_files: bool = False) -> None:
    """Fail fast on invalid values before launching GPU training."""

    if not config.model.model_name_or_path:
        raise ValueError("model.model_name_or_path cannot be empty")

    if config.quantization.load_in_4bit and config.quantization.compute_dtype == "float32":
        raise ValueError("4-bit QLoRA should use float16 or bfloat16 compute dtype, not float32")

    if config.lora.r <= 0:
        raise ValueError("lora.r must be positive")
    if config.lora.alpha <= 0:
        raise ValueError("lora.alpha must be positive")
    if not 0 <= config.lora.dropout < 1:
        raise ValueError("lora.dropout must be in [0, 1)")
    if not config.lora.target_modules:
        raise ValueError("lora.target_modules cannot be empty")

    if config.data.max_seq_length <= 0:
        raise ValueError("data.max_seq_length must be positive")
    if config.data.max_seq_length > 4096:
        raise ValueError("data.max_seq_length is unexpectedly high for Day 4 QLoRA")

    if config.training.num_train_epochs <= 0:
        raise ValueError("training.num_train_epochs must be positive")
    if config.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if config.training.per_device_train_batch_size <= 0:
        raise ValueError("training.per_device_train_batch_size must be positive")
    if config.training.gradient_accumulation_steps <= 0:
        raise ValueError("training.gradient_accumulation_steps must be positive")
    if config.training.max_grad_norm <= 0:
        raise ValueError("training.max_grad_norm must be positive")
    if config.training.effective_train_batch_size > 64:
        raise ValueError(
            "training.effective_train_batch_size is high for this project; "
            "reduce batch size or gradient accumulation"
        )

    if require_data_files:
        for path_name, data_path in (
            ("data.train_file", config.data.train_file),
            ("data.validation_file", config.data.validation_file),
        ):
            if not Path(data_path).exists():
                raise FileNotFoundError(f"{path_name} does not exist: {data_path}")


def load_sft_config(path: str | Path) -> SFTConfig:
    """Load SFT config from JSON or YAML."""

    config_path = Path(path)
    payload = _read_structured_file(config_path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Config file must contain an object: {config_path}")
    config = _from_mapping(SFTConfig, payload)
    config.validate(require_data_files=False)
    return config


def save_sft_config(config: SFTConfig, path: str | Path) -> Path:
    """Save SFT config as JSON or YAML based on file extension."""

    config.validate(require_data_files=False)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("Saving YAML requires PyYAML. Install with `pip install pyyaml`.") from error
        output_path.write_text(yaml.safe_dump(config.to_dict(), sort_keys=False), encoding="utf-8")
    else:
        output_path.write_text(json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the command-line interface for config inspection/export."""

    parser = argparse.ArgumentParser(description="Inspect or export the InstructAlign SFT config.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--save-default", type=Path, default=None)
    parser.add_argument("--require-data-files", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate and print an SFT config."""

    args = build_arg_parser().parse_args(argv)
    config = load_sft_config(args.config) if args.config else default_sft_config()
    config.validate(require_data_files=args.require_data_files)

    if args.save_default:
        output_path = save_sft_config(config, args.save_default)
        print(f"Wrote SFT config to {output_path}")
    else:
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True))

    print(f"Effective train batch size: {config.training.effective_train_batch_size}")
    return 0


def _read_structured_file(path: Path) -> Any:
    """Read JSON or YAML config files."""

    if not path.exists():
        raise FileNotFoundError(f"Config file does not exist: {path}")

    if path.suffix.lower() in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as error:
            raise RuntimeError("Loading YAML requires PyYAML. Install with `pip install pyyaml`.") from error
        return yaml.safe_load(path.read_text(encoding="utf-8"))

    return json.loads(path.read_text(encoding="utf-8"))


def _from_mapping(config_type: type, payload: Mapping[str, Any]):
    """Recursively construct dataclass configs from a mapping."""

    if not is_dataclass(config_type):
        return payload

    type_hints = get_type_hints(config_type)
    defaults = config_type()
    values: dict[str, Any] = {}
    for field_info in fields(config_type):
        if field_info.name not in payload:
            values[field_info.name] = getattr(defaults, field_info.name)
            continue

        field_value = payload[field_info.name]
        field_type = type_hints.get(field_info.name, field_info.type)
        if is_dataclass(field_type) and isinstance(field_value, Mapping):
            values[field_info.name] = _from_mapping(field_type, field_value)
        else:
            values[field_info.name] = _coerce_value(field_type, field_value)

    return config_type(**values)


def _coerce_value(expected_type: Any, value: Any) -> Any:
    """Coerce structured config values into runtime-friendly types."""

    origin = get_origin(expected_type)
    args = get_args(expected_type)

    if expected_type is Path:
        return Path(value)
    if origin is tuple:
        return tuple(value)
    if origin is Literal:
        allowed_values = set(args)
        if value not in allowed_values:
            raise ValueError(f"Expected one of {sorted(allowed_values)}, got {value!r}")
        return value

    return value


def _json_ready(value: Any) -> Any:
    """Convert Paths and tuples into JSON/YAML-friendly values."""

    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    return value


if __name__ == "__main__":
    raise SystemExit(main())
