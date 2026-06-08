"""Model conversion helpers for InstructAlign deployment.

The portfolio deployment target is a quantized model served efficiently. This
module provides a safe dry-run plan by default and an optional PEFT merge path
when the SFT+DPO adapter exists in a GPU/ML environment.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Sequence


QuantizationTarget = Literal["Q4_K_M", "Q5_K_M", "Q8_0"]


@dataclass(frozen=True)
class ConversionConfig:
    """Configuration for LoRA merge and GGUF conversion planning."""

    base_model_name_or_path: str = "mistralai/Mistral-7B-Instruct-v0.3"
    adapter_path: Path = Path("artifacts/models/mistral_sft_dpo_lora")
    merged_output_dir: Path = Path("artifacts/models/merged_sft_dpo")
    gguf_output_dir: Path = Path("artifacts/models/gguf")
    llama_cpp_dir: Path | None = None
    quantization: QuantizationTarget = "Q4_K_M"
    load_in_4bit: bool = False
    trust_remote_code: bool = False
    dry_run: bool = True


@dataclass(frozen=True)
class ConversionPlan:
    """Serializable conversion plan and command list."""

    base_model_name_or_path: str
    adapter_path: str
    merged_output_dir: str
    gguf_output_dir: str
    quantization: str
    dry_run: bool
    commands: list[str]
    notes: list[str]


def build_conversion_plan(config: ConversionConfig) -> ConversionPlan:
    """Build commands and notes for the requested conversion path."""

    merged_model_dir = config.merged_output_dir
    fp16_gguf_path = config.gguf_output_dir / "instructalign-f16.gguf"
    quantized_gguf_path = config.gguf_output_dir / f"instructalign-{config.quantization.lower()}.gguf"
    commands: list[str] = [
        "# Merge LoRA adapter into base model",
        (
            "python -m serving.convert "
            f"--base-model {shell_quote(config.base_model_name_or_path)} "
            f"--adapter-path {shell_quote(str(config.adapter_path))} "
            f"--merged-output-dir {shell_quote(str(merged_model_dir))} "
            "--merge"
        ),
    ]
    notes = [
        "Run SFT and DPO before merging; adapter_path must contain trained LoRA weights.",
        "GGUF conversion requires a local llama.cpp checkout.",
    ]

    if config.llama_cpp_dir:
        convert_script = config.llama_cpp_dir / "convert_hf_to_gguf.py"
        quantize_bin = config.llama_cpp_dir / "llama-quantize"
        if not quantize_bin.exists():
            quantize_bin = config.llama_cpp_dir / "build/bin/llama-quantize"
        commands.extend(
            [
                "# Convert merged HuggingFace model to fp16 GGUF",
                (
                    f"python {shell_quote(str(convert_script))} "
                    f"{shell_quote(str(merged_model_dir))} "
                    f"--outfile {shell_quote(str(fp16_gguf_path))} "
                    "--outtype f16"
                ),
                "# Quantize fp16 GGUF for deployment",
                (
                    f"{shell_quote(str(quantize_bin))} "
                    f"{shell_quote(str(fp16_gguf_path))} "
                    f"{shell_quote(str(quantized_gguf_path))} "
                    f"{config.quantization}"
                ),
            ]
        )
    else:
        commands.extend(
            [
                "# After cloning/building llama.cpp, rerun with:",
                (
                    "python -m serving.convert "
                    f"--llama-cpp-dir /path/to/llama.cpp "
                    f"--adapter-path {shell_quote(str(config.adapter_path))} "
                    f"--merged-output-dir {shell_quote(str(merged_model_dir))} "
                    f"--gguf-output-dir {shell_quote(str(config.gguf_output_dir))} "
                    "--dry-run"
                ),
            ]
        )

    return ConversionPlan(
        base_model_name_or_path=config.base_model_name_or_path,
        adapter_path=str(config.adapter_path),
        merged_output_dir=str(config.merged_output_dir),
        gguf_output_dir=str(config.gguf_output_dir),
        quantization=config.quantization,
        dry_run=config.dry_run,
        commands=commands,
        notes=notes,
    )


def merge_lora_adapter(config: ConversionConfig) -> Path:
    """Merge a PEFT LoRA adapter into the base model and save HF weights."""

    if not Path(config.adapter_path).exists():
        raise FileNotFoundError(
            f"Adapter path does not exist: {config.adapter_path}. Run DPO training first."
        )

    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as error:
        raise RuntimeError(
            "Merging LoRA adapters requires training dependencies. Install with "
            "`pip install -r requirements-train.txt` inside a Python 3.11 environment."
        ) from error

    model_kwargs: dict[str, Any] = {"trust_remote_code": config.trust_remote_code}
    if config.load_in_4bit:
        from transformers import BitsAndBytesConfig

        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        model_kwargs["device_map"] = "auto"

    base_model = AutoModelForCausalLM.from_pretrained(
        config.base_model_name_or_path,
        **model_kwargs,
    )
    model = PeftModel.from_pretrained(base_model, str(config.adapter_path))
    merged_model = model.merge_and_unload()
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model_name_or_path,
        trust_remote_code=config.trust_remote_code,
    )

    config.merged_output_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(config.merged_output_dir, safe_serialization=True)
    tokenizer.save_pretrained(config.merged_output_dir)
    return config.merged_output_dir


def run_llama_cpp_commands(config: ConversionConfig) -> None:
    """Run GGUF conversion/quantization commands when llama.cpp is available."""

    if config.llama_cpp_dir is None:
        raise ValueError("llama_cpp_dir is required for GGUF conversion")

    convert_script = config.llama_cpp_dir / "convert_hf_to_gguf.py"
    quantize_bin = config.llama_cpp_dir / "llama-quantize"
    if not quantize_bin.exists():
        quantize_bin = config.llama_cpp_dir / "build/bin/llama-quantize"

    if not convert_script.exists():
        raise FileNotFoundError(f"llama.cpp conversion script not found: {convert_script}")
    if not quantize_bin.exists():
        raise FileNotFoundError(f"llama.cpp quantize binary not found: {quantize_bin}")
    if not config.merged_output_dir.exists():
        raise FileNotFoundError(f"Merged model directory does not exist: {config.merged_output_dir}")

    config.gguf_output_dir.mkdir(parents=True, exist_ok=True)
    fp16_gguf_path = config.gguf_output_dir / "instructalign-f16.gguf"
    quantized_gguf_path = config.gguf_output_dir / f"instructalign-{config.quantization.lower()}.gguf"
    subprocess.run(
        [
            "python",
            str(convert_script),
            str(config.merged_output_dir),
            "--outfile",
            str(fp16_gguf_path),
            "--outtype",
            "f16",
        ],
        check=True,
    )
    subprocess.run(
        [
            str(quantize_bin),
            str(fp16_gguf_path),
            str(quantized_gguf_path),
            config.quantization,
        ],
        check=True,
    )


def save_conversion_plan(plan: ConversionPlan, output_path: str | Path) -> Path:
    """Save the conversion plan as JSON."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(plan), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def save_conversion_script(plan: ConversionPlan, output_path: str | Path) -> Path:
    """Save the conversion commands as a shell script."""

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    script_lines = ["#!/usr/bin/env bash", "set -euo pipefail", "", *plan.commands, ""]
    path.write_text("\n".join(script_lines), encoding="utf-8")
    return path


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the conversion CLI."""

    parser = argparse.ArgumentParser(description="Plan or run InstructAlign model conversion.")
    parser.add_argument("--base-model", default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--adapter-path", type=Path, default=Path("artifacts/models/mistral_sft_dpo_lora"))
    parser.add_argument("--merged-output-dir", type=Path, default=Path("artifacts/models/merged_sft_dpo"))
    parser.add_argument("--gguf-output-dir", type=Path, default=Path("artifacts/models/gguf"))
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--quantization", choices=("Q4_K_M", "Q5_K_M", "Q8_0"), default="Q4_K_M")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--convert-gguf", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--plan-output", type=Path, default=Path("artifacts/models/conversion_plan.json"))
    parser.add_argument("--script-output", type=Path, default=Path("artifacts/models/convert_to_gguf.sh"))
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Plan or execute model conversion."""

    args = build_arg_parser().parse_args(argv)
    config = ConversionConfig(
        base_model_name_or_path=args.base_model,
        adapter_path=args.adapter_path,
        merged_output_dir=args.merged_output_dir,
        gguf_output_dir=args.gguf_output_dir,
        llama_cpp_dir=args.llama_cpp_dir,
        quantization=args.quantization,
        load_in_4bit=args.load_in_4bit,
        trust_remote_code=args.trust_remote_code,
        dry_run=args.dry_run or not (args.merge or args.convert_gguf),
    )
    plan = build_conversion_plan(config)
    plan_path = save_conversion_plan(plan, args.plan_output)
    script_path = save_conversion_script(plan, args.script_output)

    if args.merge and not config.dry_run:
        merged_dir = merge_lora_adapter(config)
        print(f"Merged LoRA adapter to {merged_dir}")
    if args.convert_gguf and not config.dry_run:
        run_llama_cpp_commands(config)
        print(f"Wrote GGUF artifacts to {config.gguf_output_dir}")

    print(json.dumps(asdict(plan), indent=2, sort_keys=True))
    print(f"Wrote conversion plan to {plan_path}")
    print(f"Wrote conversion script to {script_path}")
    return 0


def shell_quote(value: str) -> str:
    """Return a simple POSIX-safe quoted value for generated commands."""

    return "'" + value.replace("'", "'\"'\"'") + "'"


def find_executable(name: str) -> str | None:
    """Return executable path if present on PATH."""

    return shutil.which(name)


if __name__ == "__main__":
    raise SystemExit(main())
