"""Configuration objects for Direct Preference Optimization (DPO).

DPO starts from the SFT policy and uses preference triples
(`prompt`, `chosen`, `rejected`) to widen the likelihood margin between the
preferred and dispreferred completions.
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
LossType = Literal["sigmoid", "hinge", "ipo", "robust"]


@dataclass(frozen=True)
class DPOModelConfig:
    """Base model, SFT adapter, and tokenizer choices."""

    base_model_name_or_path: str = "mistralai/Mistral-7B-Instruct-v0.3"
    sft_adapter_path: Path = Path("artifacts/models/mistral_sft_lora")
    tokenizer_name_or_path: str | None = None
    trust_remote_code: bool = False
    use_fast_tokenizer: bool = True


@dataclass(frozen=True)
class DPOQuantizationConfig:
    """4-bit loading settings for adapter-based DPO."""

    load_in_4bit: bool = True
    quant_type: Literal["nf4", "fp4"] = "nf4"
    compute_dtype: ComputeDType = "bfloat16"
    use_double_quant: bool = True


@dataclass(frozen=True)
class DPODataConfig:
    """Preference dataset paths and sequence limits."""

    train_file: Path = Path("artifacts/data/dpo_distractor/train.jsonl")
    validation_file: Path = Path("artifacts/data/dpo_distractor/validation.jsonl")
    max_length: int = 768
    truncation_mode: Literal["keep_start"] = "keep_start"
    precompute_ref_log_probs: bool = False


@dataclass(frozen=True)
class DPOTrainingConfig:
    """Trainer hyperparameters for preference alignment."""

    output_dir: Path = Path("artifacts/models/mistral_sft_dpo_lora")
    num_train_epochs: float = 1.0
    learning_rate: float = 5e-5
    lr_scheduler_type: SchedulerName = "cosine"
    warmup_steps: int = 50
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 8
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
    run_name: str = "mistral-7b-sciq-qlora-dpo"

    @property
    def effective_train_batch_size(self) -> int:
        """Return the batch size after gradient accumulation."""

        return self.per_device_train_batch_size * self.gradient_accumulation_steps


@dataclass(frozen=True)
class DPOObjectiveConfig:
    """DPO-specific objective controls."""

    beta: float = 0.1
    loss_type: tuple[LossType, ...] = ("sigmoid",)
    label_smoothing: float = 0.0
    disable_dropout: bool = True
    reference_free: bool = False
    sync_ref_model: bool = False


@dataclass(frozen=True)
class DPOConfig:
    """Full DPO configuration bundle."""

    model: DPOModelConfig = DPOModelConfig()
    quantization: DPOQuantizationConfig = DPOQuantizationConfig()
    data: DPODataConfig = DPODataConfig()
    training: DPOTrainingConfig = DPOTrainingConfig()
    objective: DPOObjectiveConfig = DPOObjectiveConfig()

    def validate(
        self,
        *,
        require_data_files: bool = False,
        require_sft_adapter: bool = False,
    ) -> None:
        """Validate config ranges and optionally require local artifacts."""

        validate_dpo_config(
            self,
            require_data_files=require_data_files,
            require_sft_adapter=require_sft_adapter,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-friendly dictionary."""

        return _json_ready(asdict(self))


def default_dpo_config() -> DPOConfig:
    """Return the recommended first DPO config."""

    return DPOConfig()


def validate_dpo_config(
    config: DPOConfig,
    *,
    require_data_files: bool = False,
    require_sft_adapter: bool = False,
) -> None:
    """Fail fast on invalid DPO settings before launching a GPU run."""

    if not config.model.base_model_name_or_path:
        raise ValueError("model.base_model_name_or_path cannot be empty")
    if config.quantization.load_in_4bit and config.quantization.compute_dtype == "float32":
        raise ValueError("4-bit DPO should use float16 or bfloat16 compute dtype, not float32")

    if config.data.max_length <= 0:
        raise ValueError("data.max_length must be positive")
    if config.data.max_length > 2048:
        raise ValueError("data.max_length is high for a first single-GPU DPO run")

    if config.training.num_train_epochs <= 0:
        raise ValueError("training.num_train_epochs must be positive")
    if config.training.learning_rate <= 0:
        raise ValueError("training.learning_rate must be positive")
    if config.training.learning_rate > 1e-4:
        raise ValueError("training.learning_rate is too high for DPO; keep it <= 1e-4")
    if config.training.per_device_train_batch_size <= 0:
        raise ValueError("training.per_device_train_batch_size must be positive")
    if config.training.gradient_accumulation_steps <= 0:
        raise ValueError("training.gradient_accumulation_steps must be positive")
    if config.training.max_grad_norm <= 0:
        raise ValueError("training.max_grad_norm must be positive")
    if config.training.effective_train_batch_size > 64:
        raise ValueError("training.effective_train_batch_size is high for DPO")

    if config.objective.beta <= 0:
        raise ValueError("objective.beta must be positive")
    if config.objective.beta > 1:
        raise ValueError("objective.beta is unusually high; start around 0.1")
    if not config.objective.loss_type:
        raise ValueError("objective.loss_type cannot be empty")
    if not 0 <= config.objective.label_smoothing < 0.5:
        raise ValueError("objective.label_smoothing must be in [0, 0.5)")
    if config.objective.reference_free and config.objective.sync_ref_model:
        raise ValueError("reference_free and sync_ref_model cannot both be enabled")
    if config.objective.sync_ref_model and config.data.precompute_ref_log_probs:
        raise ValueError("sync_ref_model cannot be combined with precompute_ref_log_probs")

    if require_data_files:
        for path_name, data_path in (
            ("data.train_file", config.data.train_file),
            ("data.validation_file", config.data.validation_file),
        ):
            if not Path(data_path).exists():
                raise FileNotFoundError(f"{path_name} does not exist: {data_path}")

    if require_sft_adapter and not Path(config.model.sft_adapter_path).exists():
        raise FileNotFoundError(
            "model.sft_adapter_path does not exist yet. Run SFT first or override "
            f"the path: {config.model.sft_adapter_path}"
        )


def load_dpo_config(path: str | Path) -> DPOConfig:
    """Load DPO config from JSON or YAML."""

    config_path = Path(path)
    payload = _read_structured_file(config_path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Config file must contain an object: {config_path}")
    config = _from_mapping(DPOConfig, payload)
    config.validate(require_data_files=False, require_sft_adapter=False)
    return config


def save_dpo_config(config: DPOConfig, path: str | Path) -> Path:
    """Save DPO config as JSON or YAML based on file extension."""

    config.validate(require_data_files=False, require_sft_adapter=False)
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

    parser = argparse.ArgumentParser(description="Inspect or export the InstructAlign DPO config.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--save-default", type=Path, default=None)
    parser.add_argument("--require-data-files", action="store_true")
    parser.add_argument("--require-sft-adapter", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Validate and print a DPO config."""

    args = build_arg_parser().parse_args(argv)
    config = load_dpo_config(args.config) if args.config else default_dpo_config()
    config.validate(
        require_data_files=args.require_data_files,
        require_sft_adapter=args.require_sft_adapter,
    )

    if args.save_default:
        output_path = save_dpo_config(config, args.save_default)
        print(f"Wrote DPO config to {output_path}")
    else:
        print(json.dumps(config.to_dict(), indent=2, sort_keys=True))

    print(f"Effective train batch size: {config.training.effective_train_batch_size}")
    print(f"DPO beta: {config.objective.beta}")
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
