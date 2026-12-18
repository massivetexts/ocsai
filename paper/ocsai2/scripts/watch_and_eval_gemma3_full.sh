#!/usr/bin/env bash
set -euo pipefail

APP_ID="${1:?usage: watch_and_eval_gemma3_full.sh <app_id> <model_subdir> [poll_seconds]}"
MODEL_SUBDIR="${2:?usage: watch_and_eval_gemma3_full.sh <app_id> <model_subdir> [poll_seconds]}"
POLL_SECONDS="${3:-300}"

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

echo "Watching Modal app $APP_ID for completion..."

while true; do
  app_line="$(modal app list | grep "$APP_ID" || true)"
  if [[ -z "$app_line" ]]; then
    break
  fi
  if echo "$app_line" | grep -qi "stopped"; then
    break
  fi
  sleep "$POLL_SECONDS"
done

echo "Training app $APP_ID no longer active. Launching evaluation for $MODEL_SUBDIR ..."

modal run scripts/evaluate_gemma3_270m_modal.py \
  --model-subdir "$MODEL_SUBDIR" \
  --test-file cluster_split_test_lg.jsonl \
  --top-probs 5 \
  --output-name ocsai2_lg_gemma270m_xdoty_eval_weighted5.csv \
  --dual-targets-file cluster_split_test_dual_targets.csv \
  --download-dir ../../data/results

echo "Evaluation finished."
