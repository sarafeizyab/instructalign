#!/usr/bin/env bash
set -euo pipefail

# Merge LoRA adapter into base model
python -m serving.convert --base-model 'mistralai/Mistral-7B-Instruct-v0.3' --adapter-path 'artifacts/models/mistral_sft_dpo_lora' --merged-output-dir 'artifacts/models/merged_sft_dpo' --merge
# After cloning/building llama.cpp, rerun with:
python -m serving.convert --llama-cpp-dir /path/to/llama.cpp --adapter-path 'artifacts/models/mistral_sft_dpo_lora' --merged-output-dir 'artifacts/models/merged_sft_dpo' --gguf-output-dir 'artifacts/models/gguf' --dry-run
