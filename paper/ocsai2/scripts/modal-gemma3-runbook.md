# Modal Runbook: OCSAI 2 Gemma 3 270M

This runbook uses:
- Script: `scripts/train_gemma3_270m_modal.py`
- Base model: `google/gemma-3-270m-it`
- Data: `data/training/ocsai2/*.jsonl` in the parent `ocsai-py` repo

## One-time setup

1. Install Modal CLI (done in this session):
```bash
uv tool install modal
```

2. Authenticate Modal:
```bash
modal token new
```

3. Accept Gemma license on Hugging Face (browser):
- Visit `https://huggingface.co/google/gemma-3-270m-it`
- Click the access request / terms acceptance flow

4. Create a Modal secret with your HF token:
```bash
modal secret create huggingface-secret HF_TOKEN=hf_xxx
```

## Smoke run (recommended first)

```bash
modal run scripts/train_gemma3_270m_modal.py \
  --train-file cluster_split_train_sm.jsonl \
  --val-file cluster_split_val_sm.jsonl \
  --run-name ocsai2-gemma3-270m-smoke
```

If Hugging Face gating for `google/gemma-3-270m-it` is still pending, use:

```bash
modal run scripts/train_gemma3_270m_modal.py \
  --train-file cluster_split_train_sm.jsonl \
  --val-file cluster_split_val_sm.jsonl \
  --run-name ocsai2-gemma3-270m-smoke \
  --model-id unsloth/gemma-3-270m-it
```

## Full run

```bash
modal run scripts/train_gemma3_270m_modal.py \
  --train-file cluster_split_train_lg.jsonl \
  --val-file cluster_split_val_lg.jsonl \
  --run-name ocsai2-gemma3-270m-main \
  --learning-rate 2e-5 \
  --num-train-epochs 3 \
  --per-device-train-batch-size 8 \
  --gradient-accumulation-steps 2
```

## Optional LoRA mode

Use this if you want adapter-only checkpoints:

```bash
modal run scripts/train_gemma3_270m_modal.py \
  --train-file cluster_split_train_lg.jsonl \
  --val-file cluster_split_val_lg.jsonl \
  --run-name ocsai2-gemma3-270m-lora \
  --use-lora
```

## Where outputs go

- Modal volume: `ocsai2-gemma3-artifacts`
- Each run is saved under `/artifacts/<run-name>-<timestamp>/`
- Includes model files + `metrics.json`

## What you should monitor

1. `train_loss` trend
2. `eval_loss` stability
3. Runtime/cost on `T4` (about $0.59/hour before multipliers)

## Notes

- The script uploads only the selected train/val JSONL files into a separate Modal volume (`ocsai2-training-data`) before training.
- If auto-discovery of `data/training/ocsai2` fails, pass:
  - `--local-data-dir /absolute/path/to/ocsai-py/data/training/ocsai2`
- The default model ID is `google/gemma-3-270m-it` (gated on HF). You can override with `--model-id`.
