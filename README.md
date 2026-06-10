# InstructAlign

InstructAlign is an end-to-end instruction-alignment project for science question answering. It builds a clean SciQ training set, formats supervised fine-tuning data, creates DPO preference pairs, prepares QLoRA training configs, evaluates aligned outputs, and exposes a small FastAPI serving layer.

The project is designed as a portfolio-quality ML engineering pipeline: reproducible data prep first, GPU training second, then evaluation and deployment.

## Current Status

- Data pipeline is implemented and validated on SciQ.
- SFT and DPO training scripts are ready for a Python GPU environment.
- Dry-run training checks pass locally without loading GPU libraries.
- Evaluation, ablation, heuristic judge, and mock API serving are implemented.
- Full model adapters are generated only after running SFT/DPO on a GPU.

## Pipeline

```text
SciQ
  -> load and inspect
  -> filter bad or duplicated examples
  -> format as Alpaca-style SFT records
  -> validate final train/validation/test splits
  -> build DPO chosen/rejected pairs
  -> QLoRA SFT
  -> DPO alignment
  -> metric, ablation, and judge evaluation
  -> FastAPI serving
```

## Repository Layout

```text
data/          Dataset loading, filtering, formatting, splitting, and DPO pair building
training/      SFT/DPO configs, QLoRA training entrypoints, and callbacks
evaluation/    Metric reports, dry-run harness, ablation, and heuristic/OpenAI judge
serving/       FastAPI schemas, server, and model conversion planning
scripts/       Convenience server launcher
artifacts/     Generated configs, data, reports, and model outputs
```

## Setup

Use Python 3.11 where possible, especially for GPU training dependency compatibility.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For training:

```bash
pip install -r requirements-train.txt
```

For evaluation extras:

```bash
pip install -r requirements-eval.txt
```

For API serving:

```bash
pip install -r requirements-serving.txt
```

Optional Hugging Face authentication improves download reliability and may be required for gated models:

```bash
huggingface-cli login
```

## Data Preparation

Preview the full pipeline on a small sample:

```bash
python -m data.pipeline --scan-limit 100 --output-root artifacts/data_pipeline_preview
```

Build the full SciQ artifacts:

```bash
python -m data.pipeline --output-root artifacts/data
```

Build DPO preference pairs from distractor answers:

```bash
python -m data.dpo_builder \
  --input-dir artifacts/data/sft_final \
  --output-dir artifacts/data/dpo_distractor
```

Current full-data result:

```text
SFT splits: train=11573, validation=985, test=984
Cross-split overlaps after filtering: 0
DPO pairs: 11566 total, train=10988, validation=578
Skipped DPO rows: 7 rejected responses containing the correct answer
```

## Training

Training should run in a GPU environment. The local CPU/base conda environment can validate data and dry runs, but it should not be used for Mistral-7B QLoRA training.

Check GPU availability:

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no cuda")
print(torch.cuda.is_bf16_supported() if torch.cuda.is_available() else "no bf16")
PY
```

If the GPU does not support bfloat16, change both training configs from `bfloat16` to `float16`:

```bash
python - <<'PY'
from pathlib import Path

for path in ["artifacts/configs/sft_config.yaml", "artifacts/configs/dpo_config.yaml"]:
    config_path = Path(path)
    config_path.write_text(
        config_path.read_text().replace("compute_dtype: bfloat16", "compute_dtype: float16")
    )
PY
```

Run an SFT dry run:

```bash
python -m training.sft_train --dry-run --limit-train 2 --limit-eval 2
```

Run SFT:

```bash
python -m training.sft_train --config artifacts/configs/sft_config.yaml
```

The SFT LoRA adapter is saved to:

```text
artifacts/models/mistral_sft_lora
```

Run a DPO dry run after SFT exists:

```bash
python -m training.dpo_train --dry-run --limit-train 2 --limit-eval 2
```

Run DPO:

```bash
python -m training.dpo_train --config artifacts/configs/dpo_config.yaml
```

The DPO LoRA adapter is saved to:

```text
artifacts/models/mistral_sft_dpo_lora
```

Resume from a checkpoint:

```bash
python -m training.sft_train \
  --config artifacts/configs/sft_config.yaml \
  --resume-from-checkpoint artifacts/models/mistral_sft_lora/checkpoint-250
```

For a quick GPU smoke run:

```bash
python -m training.sft_train \
  --config artifacts/configs/sft_config.yaml \
  --limit-train 1000 \
  --limit-eval 100
```

## Colab Notes

Colab runs on a remote VM, so it cannot directly see a local VS Code folder. The recommended workflow is:

```python
!git clone https://github.com/YOUR_USERNAME/instructalign.git
%cd instructalign
!pip install -r requirements-train.txt
!python -m data.pipeline --output-root artifacts/data
!python -m data.dpo_builder --input-dir artifacts/data/sft_final --output-dir artifacts/data/dpo_distractor
!python -m training.sft_train --dry-run --limit-train 2 --limit-eval 2
```

Then run the real SFT command once the GPU check passes.

If Colab may disconnect, lower `save_steps` in `artifacts/configs/sft_config.yaml` before training so checkpoints appear earlier.

## Evaluation

Run a dry-run comparison harness with mock models:

```bash
python -m evaluation.harness \
  --dry-run \
  --limit 20 \
  --output-dir artifacts/evaluation/harness_dry_run
```

Run ablation on the harness outputs:

```bash
python -m evaluation.ablation \
  --evaluation-dir artifacts/evaluation/harness_dry_run \
  --output-dir artifacts/evaluation/ablation_dry_run
```

Run the heuristic judge:

```bash
python -m evaluation.judge \
  --evaluation-dir artifacts/evaluation/harness_dry_run \
  --output-dir artifacts/evaluation/judge_dry_run \
  --limit 20
```

After real adapters exist, run the harness without `--dry-run`:

```bash
python -m evaluation.harness \
  --test-file artifacts/data/sft_final/test.jsonl \
  --output-dir artifacts/evaluation/harness_real \
  --sft-adapter artifacts/models/mistral_sft_lora \
  --dpo-adapter artifacts/models/mistral_sft_dpo_lora \
  --load-in-4bit
```

## Serving

Start the local mock API:

```bash
python -m scripts.serve --host 127.0.0.1 --port 8001
```

Health check:

```bash
curl http://127.0.0.1:8001/health
```

Generate:

```bash
curl -X POST http://127.0.0.1:8001/generate \
  -H 'Content-Type: application/json' \
  -d '{"input":"What is photosynthesis?"}'
```

The mock backend is intentionally lightweight. For real GPU inference, set the transformers backend environment variables before launching:

```bash
export INSTRUCTALIGN_ENGINE=transformers
export INSTRUCTALIGN_ADAPTER_PATH=artifacts/models/mistral_sft_dpo_lora
export INSTRUCTALIGN_DEVICE=cuda
python -m scripts.serve --host 127.0.0.1 --port 8001
```

## Model Conversion

Generate a conversion plan:

```bash
python -m serving.convert --dry-run
```

Merge and GGUF conversion are planned through `serving.convert`; actual GGUF export requires a compatible local `llama.cpp` checkout.

## Notes

- `artifacts/data/` and `artifacts/evaluation/` are reproducible outputs.
- `artifacts/models/` is where checkpoints, LoRA adapters, merged models, and conversion outputs are written.
- The default base model is `mistralai/Mistral-7B-Instruct-v0.3`.
- Use a GPU notebook or GPU SSH server with `tmux` for long training runs.
