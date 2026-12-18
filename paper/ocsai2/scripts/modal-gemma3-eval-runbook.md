# Modal Runbook: OCSAI 2 Gemma 3 270M Evaluation

This matches the existing OCSAI 2 evaluation flow:
- generate a per-example evaluation CSV
- generate a metadata JSON summary
- run dual-target evaluation against both cluster and original targets
- update the metadata JSON with the same `dual_target` summary used in existing OCSAI 2 results

## 1. Confirm training is finished

```bash
modal app list
modal volume ls ocsai2-gemma3-artifacts /
```

Look for the final training directory, for example:
- `ocsai2-gemma3-270m-main-20260313-024029`

When training has completed successfully, the root of that directory should contain the final files:
- `model.safetensors`
- `config.json`
- tokenizer files

## 2. Run the main evaluation

```bash
modal run scripts/evaluate_gemma3_270m_modal.py \
  --model-subdir ocsai2-gemma3-270m-main-20260313-024029 \
  --test-file cluster_split_test_lg.jsonl \
  --top-probs 5 \
  --output-name ocsai2_lg_gemma270m_eval_weighted5.csv \
  --dual-targets-file cluster_split_test_dual_targets.csv \
  --download-dir ../../data/results
```

This writes results into the Modal artifact volume under:
- `/ocsai2-gemma3-270m-main-20260313-024029/eval/`

It also downloads these files to `../../data/results/`:
- `ocsai2_lg_gemma270m_eval_weighted5.csv`
- `ocsai2_lg_gemma270m_eval_weighted5.metadata.json`
- `ocsai2_lg_gemma270m_dual_eval_weighted5.csv`

The metadata JSON will be updated locally with:
- `dual_target.vs_cluster_averaged`
- `dual_target.vs_original_per_language`

If weighted scoring is unavailable for a given checkpoint, the pipeline automatically falls back to top-1 `prediction` for metadata and dual-target postprocessing.

## 3. Optional: run dual-target evaluation manually

This is no longer necessary for the normal pipeline, but you can still run it directly:

```bash
uv run python ../../scripts/dual_target_eval.py \
  --eval ../../data/results/ocsai2_lg_gemma270m_eval_weighted5.csv \
  --dual-targets ../../data/training/ocsai2/cluster_split_test_dual_targets.csv \
  --output ../../data/results/ocsai2_lg_gemma270m_dual_eval_weighted5.csv
```

## 4. Optional: evaluate an intermediate checkpoint

If you want to inspect an in-progress checkpoint instead of the final root model:

```bash
modal run scripts/evaluate_gemma3_270m_modal.py \
  --model-subdir ocsai2-gemma3-270m-main-20260313-024029 \
  --checkpoint-subdir checkpoint-3500 \
  --test-file cluster_split_test_lg.jsonl \
  --top-probs 5 \
  --output-name ocsai2_lg_gemma270m_ckpt3500_eval_weighted5.csv \
  --dual-targets-file cluster_split_test_dual_targets.csv \
  --download-dir ../../data/results
```

Use that only for progress checks, not the paper's main reported result.

## 5. Monitor cost and progress

```bash
modal billing report --for today -r h
modal app logs <app_id>
```
