"""Launch QLoRA supervised fine-tuning for InstructAlign.

The script converts the Day 1 Alpaca/ChatML artifacts into TRL's supported
prompt-completion format, builds a LoRA-wrapped SFTTrainer, and saves adapter
weights plus a small training manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from training.callbacks import build_sft_callback_config, create_hf_training_callbacks
from training.sft_config import SFTConfig as ProjectSFTConfig
from training.sft_config import load_sft_config, validate_sft_config


def load_prompt_completion_dataset(
    path: str | Path,
    *,
    template: str,
    eos_token: str | None = None,
    append_eos_token: bool = True,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL SFT records and convert them into TRL prompt-completion rows."""

    raw_records = read_jsonl(path)
    selected_records = raw_records if limit is None else raw_records[:limit]
    return [
        to_prompt_completion_record(
            record,
            template=template,
            eos_token=eos_token,
            append_eos_token=append_eos_token,
        )
        for record in selected_records
    ]


def to_prompt_completion_record(
    record: Mapping[str, Any],
    *,
    template: str,
    eos_token: str | None = None,
    append_eos_token: bool = True,
) -> dict[str, Any]:
    """Convert one formatted SFT record into a TRL-compatible training row."""

    if template == "alpaca":
        prompt = build_alpaca_prompt(record)
        completion = _clean_text(record["output"])
        if append_eos_token and eos_token and not completion.endswith(eos_token):
            completion = f"{completion}{eos_token}"
        return {
            "prompt": prompt,
            "completion": completion,
            "id": record.get("id"),
        }

    if template == "chatml":
        messages = list(record["messages"])
        if not messages or messages[-1].get("role") != "assistant":
            raise ValueError(f"ChatML record must end with an assistant message: {record.get('id')}")
        return {
            "prompt": messages[:-1],
            "completion": [messages[-1]],
            "id": record.get("id"),
        }

    raise ValueError(f"Unsupported SFT template: {template}")


def build_alpaca_prompt(record: Mapping[str, Any]) -> str:
    """Render an Alpaca instruction/input pair as a completion prompt."""

    instruction = _clean_text(record["instruction"])
    prompt_input = _clean_text(record["input"])
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Input:\n"
        f"{prompt_input}\n\n"
        "### Response:\n"
    )


def build_trainer(
    config: ProjectSFTConfig,
    *,
    limit_train: int | None = None,
    limit_eval: int | None = None,
):
    """Build a TRL SFTTrainer from the project config."""

    _require_training_dependencies()

    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer
    from trl import SFTConfig as TRLSFTConfig
    from trl import SFTTrainer

    import torch

    validate_training_environment(config, torch)
    tokenizer_name = config.model.tokenizer_name_or_path or config.model.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name,
        use_fast=config.model.use_fast_tokenizer,
        trust_remote_code=config.model.trust_remote_code,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_rows = load_prompt_completion_dataset(
        config.data.train_file,
        template=config.data.text_template,
        eos_token=tokenizer.eos_token,
        append_eos_token=config.data.append_eos_token,
        limit=limit_train,
    )
    eval_rows = load_prompt_completion_dataset(
        config.data.validation_file,
        template=config.data.text_template,
        eos_token=tokenizer.eos_token,
        append_eos_token=config.data.append_eos_token,
        limit=limit_eval,
    )

    trainer_args = TRLSFTConfig(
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
        max_length=config.data.max_seq_length,
        packing=config.data.packing,
        completion_only_loss=True,
        model_init_kwargs=build_model_init_kwargs(config, torch),
    )
    peft_config = LoraConfig(
        r=config.lora.r,
        lora_alpha=config.lora.alpha,
        lora_dropout=config.lora.dropout,
        bias=config.lora.bias,
        task_type=config.lora.task_type,
        target_modules=list(config.lora.target_modules),
    )

    return SFTTrainer(
        model=config.model.model_name_or_path,
        args=trainer_args,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(eval_rows),
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=create_hf_training_callbacks(build_sft_callback_config(config)),
    )


def build_model_init_kwargs(config: ProjectSFTConfig, torch_module) -> dict[str, Any]:
    """Build model loading kwargs consumed by TRL's SFTConfig."""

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


def train_sft(
    config: ProjectSFTConfig,
    *,
    resume_from_checkpoint: str | bool | None = None,
    limit_train: int | None = None,
    limit_eval: int | None = None,
) -> dict[str, Any]:
    """Run SFT training and save the final LoRA adapter."""

    validate_sft_config(config, require_data_files=True)
    trainer = build_trainer(config, limit_train=limit_train, limit_eval=limit_eval)
    train_output = trainer.train(resume_from_checkpoint=resume_from_checkpoint)
    trainer.save_model(str(config.training.output_dir))
    trainer.processing_class.save_pretrained(str(config.training.output_dir))

    metrics = dict(train_output.metrics)
    metrics_path = Path(config.training.output_dir) / "train_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest_path = save_training_manifest(config, metrics=metrics)
    return {
        "metrics": metrics,
        "metrics_path": str(metrics_path),
        "manifest_path": str(manifest_path),
        "output_dir": str(config.training.output_dir),
    }


def dry_run(config: ProjectSFTConfig, *, limit_train: int = 3, limit_eval: int = 3) -> dict[str, Any]:
    """Validate files and render a few examples without importing GPU libraries."""

    validate_sft_config(config, require_data_files=True)
    train_rows = load_prompt_completion_dataset(
        config.data.train_file,
        template=config.data.text_template,
        eos_token="<eos>",
        append_eos_token=config.data.append_eos_token,
        limit=limit_train,
    )
    eval_rows = load_prompt_completion_dataset(
        config.data.validation_file,
        template=config.data.text_template,
        eos_token="<eos>",
        append_eos_token=config.data.append_eos_token,
        limit=limit_eval,
    )
    return {
        "train_examples": len(train_rows),
        "eval_examples": len(eval_rows),
        "sample": train_rows[0] if train_rows else {},
        "effective_batch_size": config.training.effective_train_batch_size,
    }


def validate_training_environment(config: ProjectSFTConfig, torch_module) -> None:
    """Catch common GPU/precision issues before model loading starts."""

    if not torch_module.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available. QLoRA training a 7B model should run on a GPU "
            "environment such as Colab A100, RunPod, or Lambda Labs."
        )

    if _uses_bf16(config) and not torch_module.cuda.is_bf16_supported():
        raise RuntimeError(
            "This GPU does not support bfloat16. Change `quantization.compute_dtype` "
            "to `float16` in the SFT config for T4/V100-style GPUs."
        )


def save_training_manifest(
    config: ProjectSFTConfig,
    *,
    metrics: Mapping[str, Any],
) -> Path:
    """Save training config and metrics beside the adapter weights."""

    output_dir = Path(config.training.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "config": config.to_dict(),
        "metrics": dict(metrics),
        "adapter_type": "qlora_lora",
        "train_file": str(config.data.train_file),
        "validation_file": str(config.data.validation_file),
    }
    manifest_path = output_dir / "sft_training_manifest.json"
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
    """Create the command-line interface for SFT training."""

    parser = argparse.ArgumentParser(description="Run QLoRA SFT training for InstructAlign.")
    parser.add_argument("--config", type=Path, default=Path("artifacts/configs/sft_config.yaml"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-train", type=int, default=None)
    parser.add_argument("--limit-eval", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run dry-run validation or actual SFT training."""

    args = build_arg_parser().parse_args(argv)
    config = load_sft_config(args.config)

    if args.dry_run:
        result = dry_run(
            config,
            limit_train=args.limit_train or 3,
            limit_eval=args.limit_eval or 3,
        )
    else:
        if config.training.report_to == "wandb":
            os.environ.setdefault("WANDB_PROJECT", config.training.wandb_project)
        result = train_sft(
            config,
            resume_from_checkpoint=args.resume_from_checkpoint,
            limit_train=args.limit_train,
            limit_eval=args.limit_eval,
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _require_training_dependencies() -> None:
    """Import-check the optional training stack with a helpful error."""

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


def _uses_bf16(config: ProjectSFTConfig) -> bool:
    """Return True when trainer precision should be bf16."""

    return config.quantization.compute_dtype == "bfloat16"


def _uses_fp16(config: ProjectSFTConfig) -> bool:
    """Return True when trainer precision should be fp16."""

    return config.quantization.compute_dtype == "float16"


def _clean_text(value: Any) -> str:
    """Normalize null-ish values to stripped strings."""

    if value is None:
        return ""
    return str(value).strip()


if __name__ == "__main__":
    raise SystemExit(main())
