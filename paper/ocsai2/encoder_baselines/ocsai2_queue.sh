#!/bin/bash
# Serial Ocsai 2 local queue: one job at a time. Dec 13 runs used
# TRAIN_ARGS="--device cpu --train-embeddings --minutes 240" after MPS memory failures.
set -u
cd "$(dirname "$0")/.." || exit 1
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_MPS_LOW_WATERMARK_RATIO=0.25
# Without a cap, per-shape MPS caches grew to ~9 GB on the 16 GB Mini (Dec 13).
run=".venv/ocsai2-runs/$(date +%Y%m%d-%H%M)"
mkdir -p "$run" || exit 1
for m in ${MODELS:-me5-small pmminilm-l12 mt5-small xlmr-base}; do
  echo "$(date) start $m" >> "$run/queue.log"
  hw=0.5; [ "$m" = xlmr-base ] && hw=0.75
  PYTORCH_MPS_HIGH_WATERMARK_RATIO=$hw .venv/bin/python -u experiments/ocsai2_regression.py "$m" --out "$run/$m" ${TRAIN_ARGS:-} > "$run/$m.log" 2>&1
  status=$?; echo "$(date) $m exited $status" >> "$run/queue.log"
done
[ -n "${SKIP_BASELINES:-}" ] && exit 0
echo "$(date) start baselines" >> "$run/queue.log"
PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.5 .venv/bin/python -u experiments/ocsai2_baselines.py --out "$run/baselines" > "$run/baselines.log" 2>&1
status=$?; echo "$(date) baselines exited $status" >> "$run/queue.log"
