"""Launch Direct Preference Optimization (DPO) for InstructAlign.

This script starts from the SFT LoRA adapter, loads preference triples, and
trains a DPO-aligned adapter against the SFT policy/reference behavior.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.callbacks import build_dpo_callback_config, create_hf_training_callbacks
from training.dpo_config import DPOConfig as ProjectDPOConfig
from training.dpo_config import load_dpo_config, validate_dpo_config


REQUIRED_DPO_FIELDS = ("prompt", "chosen", "rejected")


def load_preference_dataset(
    path: str | Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load DPO prompt/chosen/rejected JSONL records."""

    raw_records = read_jsonl(path)
    selected_records = raw_records if limit is None else raw_records[:limit]
    return [validate_preference_record(record) for record in selected_records]


def validate_preference_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and normalize one DPO preference record."""

    missing_fields = sorted(set(REQUIRED_DPO_FIELDS) - set(record))
    if missing_fields:
        joined_fields = ", ".join(missing_fields)
        raise ValueError(f"DPO record {record.get('id', '<unknown>')} missing fields: {joined_fields}")

    prompt = _clean_prompt(record["prompt"])
    chosen = _clean_text(record["chosen"])
    rejected = _clean_text(record["rejected"])
    if not prompt:
        raise ValueError(f"DPO record {record.get('id', '<unknown>')} has empty prompt")
    if not chosen:
        raise ValueError(f"DPO record {record.get('id', '<unknown>')} has empty chosen response")
    if not rejected:
        raise ValueError(f"DPO record {record.get('id', '<unknown>')} has empty rejected response")
    if _normalize_for_matching(chosen) == _normalize_for_matching(rejected):
        raise ValueError(f"DPO record {record.get('id', '<unknown>')} has identical chosen/rejected")

    return {
        "id": record.get("id"),
        "prompt": prompt,
        "chosen": chosen,
        "rejected": rejected,
        "metadata": dict(record.get("metadata", {})),
    }


def build_trainer(
    config: ProjectDPOConfig,
    *,
    limit_train: int | None = None,
    limit_eval: int | None = None,
):
    """Build a TRL DPOTrainer from the project config."""

    _require_training_dependencies()

    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig as TRLDPOConfig
    from trl import DPOTrainer

    import torch

    validate_training_environment(config, torch)
    tokenizer_name = config.model.tokenizer_name_or_path or config.model.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=config.model.use_fast_tokenizer,
        trust_remote_code=config.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base_model = AutoModelForCausalLM.from_pretrained(
        config.model.base_model_name_or_path,
        **build_model_init_kwargs(config, torch),
    )
    model = PeftModel.from_pretrained(
        base_model,
        str(config.model.sft_adapter_path),
        is_trainable=True,
    )
    if config.training.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    train_rows = load_preference_dataset(config.data.train_file, limit=limit_train)
    eval_rows = load_preference_dataset(config.data.validation_file, limit=limit_eval)

    trainer_args = TRLDPOConfig(
        output_dir=str(config.training.output_dir),
        per_device_train_batch_size=config.training.per_device_train_batch_size,
        per_device_eval_batch_size=config.training.per_device_eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        num_train_epochs=config.training.num_train_epochs,
        learning_rate=config.training.learning_rate,
        lr_scheduler_type=config.training.lr_scheduler_type,
        warmup_steps=config.training.warmup_steps,
        optim=config.training.optim,
        weight_decay=config.training.weight_decay,
        max_grad_norm=config.training.max_grad_norm,
        logging_steps=config.training.logging_steps,
        eval_strategy="steps",
        eval_steps=config.training.eval_steps,
        save_strategy="steps",
        save_steps=config.training.save_steps,
        save_total_limit=config.training.save_total_limit,
        gradient_checkpointing=config.training.gradient_checkpointing,
        bf16=_uses_bf16(config),
        fp16=_uses_fp16(config),
        report_to=config.training.report_to,
        run_name=config.training.run_name,
        seed=config.training.seed,
        max_length=config.data.max_length,
        truncation_mode=config.data.truncation_mode,
        precompute_ref_log_probs=config.data.precompute_ref_log_probs,
        beta=config.objective.beta,
        loss_type=list(config.objective.loss_type),
        label_smoothing=config.objective.label_smoothing,
        disable_dropout=config.objective.disable_dropout,
        sync_ref_model=config.objective.sync_ref_model,
    )

    return DPOTrainer(
        model=model,
        ref_model=None,
        args=trainer_args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(eval_rows),
        processing_class=tokenizer,
        callbacks=create_hf_training_callbacks(build_dpo_callback_config(config)),
    )


def build_model_init_kwargs(config: ProjectDPOConfig, torch_module) -> dict[str, Any]:
    """Build base model loading kwargs for adapter-based DPO."""

    kwargs: dict[str, Any] = {
        "trust_remote_code": config.model.trust_remote_code,
        "device_map": "auto",
    }
    if config.quantization.load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=config.quantization.quant_type,
            bnb_4bit_compute_dtype=_torch_dtype(config.quantization.compute_dtype, torch_module),
            bnb_4bit_use_double_quant=config.quantization.use_double_quant,
        )
    else:
        kwargs["torch_dtype"] = _torch_dtype(config.quantization.compute_dtype, torch_module)

    return kwargs


def train_dpo(
    config: ProjectDPOConfig,
    *,
    resume_from_checkpoint: str | bool | None = None,
    limit_train: int | None = None,
    limit_eval: int | None = None,
) -> dict[str, Any]:
    """Run DPO training and save the aligned LoRA adapter."""

    validate_dpo_config(config, require_data_files=True, require_sft_adapter=True)
    if config.objective.reference_free:
        raise ValueError("reference_free=True is not wired for this trainer path")

    trainer = build_trainer(config, limit_train=limit_train, limit_eval=limit_eval)
    train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(config.training.output_dir))
    trainer.processing_class.save_pretrained(str(config.training.output_dir))

    metrics = dict(train_output.metrics)
    metrics_path = Path(config.training.output_dir) / "dpo_train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = save_training_manifest(config, metrics=metrics)
    return {
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "manifest_path": str(manifest_path),
        "output_dir": str(config.training.output_dir),
    }


def dry_run(config: ProjectDPOConfig, *, limit_train: int = 3, limit_eval: int = 3) -> dict[str, Any]:
    """Validate preference files and render a few examples without GPU imports."""

    validate_dpo_config(config, require_data_files=True, require_sft_adapter=False)
    train_rows = load_preference_dataset(config.data.train_file, limit=limit_train)
    eval_rows = load_preference_dataset(config.data.validation_file, limit=limit_eval)
    return {
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "sample": train_rows[0] if train_rows else {},
        "effective_batch_size": config.training.effective_train_batch_size,
        "beta": config.objective.beta,
    }


def validate_training_environment(config: ProjectDPOConfig, torch_module) -> None:
    """Catch common GPU/precision issues before model loading starts."""

    if not torch_module.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. DPO for a 7B model should run on a GPU "
            "environment after SFT adapter training."
        )

    if _uses_bf16(config) and not torch_module.cuda.is_bf16_supported():
        raise RuntimeError(
            "This GPU does not support bfloat16. Change `quantization.compute_dtype` "
            "to `float16` in the DPO config for T4/V100-style GPUs."
        )


def save_training_manifest(
    config: ProjectDPOConfig,
    *,
    metrics: Mapping[str, Any],
) -> Path:
    """Save DPO config and metrics beside the adapter weights."""

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": config.to_dict(),
        "metrics": dict(metrics),
        "adapter_type": "qlora_lora_dpo",
        "train_file": str(config.data.train_file),
        "validation_file": str(config.data.validation_file),
        "sft_adapter_path": str(config.model.sft_adapter_path),
    }
    manifest_path = output_dir / "dpo_training_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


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
    """Create the command-line interface for DPO training."""

    parser = argparse.ArgumentParser(description="Run QLoRA DPO training for InstructAlign.")
    parser.add_argument("--config", type=Path, default=Path("artifacts/configs/dpo_config.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-eval", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run dry-run validation or actual DPO training."""

    args = build_arg_parser().parse_args(argv)
    config = load_dpo_config(args.config)

    if args.dry_run:
        result = dry_run(
            config,
            limit_train=args.limit_train or 3,
            limit_eval=args.limit_eval or 3,
        )
    else:
        if config.training.report_to == "wandb":
            os.environ.setdefault("WANDB_PROJECT", config.training.wandb_project)
        result = train_dpo(
            config,
            resume_from_checkpoint=args.resume_from_checkpoint,
            limit_train=args.limit_train,
            limit_eval=args.limit_eval,
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _require_training_dependencies() -> None:
    """Import-check the optional DPO training stack with a helpful error."""

    missing_packages: list[str] = []
    for package_name in ("accelerate", "peft", "torch", "transformers", "trl"):
        try:
            __import__(package_name)
        except ImportError:
            missing_packages.append(package_name)

    if missing_packages:
        joined_packages = ", ".join(missing_packages)
        raise RuntimeError(
            f"Missing training dependencies: {joined_packages}. Install with "
            "`pip install -r requirements-train.txt` inside a Python 3.11 environment."
        )


def _torch_dtype(dtype_name: str, torch_module):
    """Map config strings to torch dtype objects."""

    if dtype_name == "bfloat16":
        return torch_module.bfloat16
    if dtype_name == "float16":
        return torch_module.float16
    if dtype_name == "float32":
        return torch_module.float32
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _uses_bf16(config: ProjectDPOConfig) -> bool:
    """Return True when trainer precision should be bf16."""

    return config.quantization.compute_dtype == "bfloat16"


def _uses_fp16(config: ProjectDPOConfig) -> bool:
    """Return True when trainer precision should be fp16."""

    return config.quantization.compute_dtype == "float16"


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


def _clean_prompt(value: Any) -> str:
    """Normalize prompt text while preserving the completion boundary."""

    if value is None:
        return ""

    prompt = str(value).strip()
    if prompt.endswith("### Response:"):
        return f"{prompt}\n"
    return prompt


def _normalize_for_matching(value: Any) -> str:
    """Normalize text for chosen/rejected equality checks."""

    return " ".join(_clean_text(value).lower().split())


if __name__ == "__main__":
    raise SystemExit(main())
