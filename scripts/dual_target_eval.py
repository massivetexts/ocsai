#!/usr/bin/env python3
"""Evaluate OCSAI 2 predictions against both cluster-averaged and original per-language targets.

Takes an evaluation CSV (output from evaluate_ocsai2.py) and merges it with the
dual-target test dataset to compute correlations against both target types.

Usage:
    python scripts/dual_target_eval.py \
        --eval data/results/ocsai2_lg_41mini_eval.csv \
        --dual-targets data/training/ocsai2/cluster_split_test_dual_targets.csv \
        --output data/results/ocsai2_lg_41mini_dual_eval.csv
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr


def main():
    parser = argparse.ArgumentParser(description="Dual-target evaluation for OCSAI 2")
    parser.add_argument("--eval", required=True, help="Path to evaluation CSV with predictions")
    parser.add_argument("--dual-targets", required=True, help="Path to dual-target test CSV")
    parser.add_argument("--output", help="Path to save merged results CSV")
    parser.add_argument("--pred-col", default=None,
                        help="Prediction column to use (default: weighted_prediction if present, else prediction)")
    args = parser.parse_args()

    eval_path = Path(args.eval)
    dual_path = Path(args.dual_targets)

    if not eval_path.exists():
        print(f"Error: {eval_path} not found", file=sys.stderr)
        sys.exit(1)
    if not dual_path.exists():
        print(f"Error: {dual_path} not found", file=sys.stderr)
        sys.exit(1)

    eval_df = pd.read_csv(eval_path)
    dual_df = pd.read_csv(dual_path)

    # Determine prediction column
    pred_col = args.pred_col
    if pred_col is None:
        pred_col = "weighted_prediction" if "weighted_prediction" in eval_df.columns else "prediction"

    print(f"Eval file:     {eval_path} ({len(eval_df)} rows)")
    print(f"Dual targets:  {dual_path} ({len(dual_df)} rows)")
    print(f"Pred column:   {pred_col}")

    # Content-based merge: extract response/prompt from user_prompt and match to dual targets
    def extract_response(up):
        m = re.search(r'RESPONSE:\s*`(.+?)`', up, re.DOTALL)
        return m.group(1).strip() if m else None

    def extract_prompt(up):
        m = re.search(r'PROMPT:\s*(.+?)(?:\n|$)', up)
        return m.group(1).strip() if m else None

    eval_df["_response"] = eval_df["user_prompt"].apply(extract_response)
    eval_df["_prompt"] = eval_df["user_prompt"].apply(extract_prompt)

    # Clean dual_df response (some have trailing backticks)
    dual_df["_response"] = dual_df["response"].str.strip().str.rstrip("`").str.strip()
    dual_df["_prompt"] = dual_df["prompt"].str.strip()

    # Deduplicate dual_df on merge keys
    dual_dedup = dual_df.drop_duplicates(subset=["_prompt", "_response"], keep="first")

    merged = eval_df.merge(
        dual_dedup[["_prompt", "_response", "cluster_target", "original_target", "language"]],
        on=["_prompt", "_response"],
        how="left",
        suffixes=("", "_dual"),
    )
    matched = merged["cluster_target"].notna().sum()
    print(f"Content merge:  {matched}/{len(merged)} rows matched")

    # Use language from dual targets if not in eval
    if "language" not in eval_df.columns or eval_df["language"].isna().all():
        merged["language"] = merged["language_dual"] if "language_dual" in merged.columns else merged.get("language")
    else:
        lang_col = "language_dual" if "language_dual" in merged.columns else "language"
        if lang_col != "language":
            merged["language"] = merged["language"].fillna(merged[lang_col])

    # Clean up temp columns
    merged.drop(columns=["_response", "_prompt"], inplace=True, errors="ignore")
    if "language_dual" in merged.columns:
        merged.drop(columns=["language_dual"], inplace=True)

    valid = merged.dropna(subset=[pred_col])

    def compute_metrics(targets, predictions, label):
        v = pd.DataFrame({"t": targets, "p": predictions}).dropna()
        if len(v) < 3:
            return None
        r, p = pearsonr(v["t"], v["p"])
        rmse = np.sqrt(np.mean((v["t"] - v["p"]) ** 2))
        mae = np.mean(np.abs(v["t"] - v["p"]))
        return {"label": label, "n": len(v), "r": round(r, 4), "rmse": round(rmse, 4), "mae": round(mae, 4)}

    # Overall
    print(f"\n{'='*70}")
    print(f"OVERALL ({pred_col})")
    print(f"{'='*70}")

    for target_col, label in [("cluster_target", "Cluster-averaged"), ("original_target", "Original per-language")]:
        m = compute_metrics(valid[target_col], valid[pred_col], label)
        if m:
            print(f"  vs {label:25s}: r={m['r']:.4f}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  (n={m['n']})")

    # By language
    print(f"\n{'='*70}")
    print(f"BY LANGUAGE ({pred_col})")
    print(f"{'='*70}")
    print(f"  {'Lang':<6} {'n':>6}  {'r (cluster)':>12}  {'r (original)':>13}  {'r diff':>8}")
    print(f"  {'-'*50}")

    for lang, group in sorted(valid.groupby("language"), key=lambda x: -len(x[1])):
        if len(group) < 10:
            continue
        r_cluster, _ = pearsonr(group["cluster_target"], group[pred_col])
        r_original, _ = pearsonr(group["original_target"], group[pred_col])
        diff = r_cluster - r_original
        print(f"  {lang:<6} {len(group):>6}  {r_cluster:>12.4f}  {r_original:>13.4f}  {diff:>+8.4f}")

    # Also show prediction vs both targets
    if "prediction" in merged.columns and pred_col != "prediction":
        print(f"\n{'='*70}")
        print(f"TOP-1 PREDICTION (for reference)")
        print(f"{'='*70}")
        for target_col, label in [("cluster_target", "Cluster-averaged"), ("original_target", "Original per-language")]:
            v = merged.dropna(subset=["prediction"])
            m = compute_metrics(v[target_col], v["prediction"], label)
            if m:
                print(f"  vs {label:25s}: r={m['r']:.4f}  RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  (n={m['n']})")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_csv(out_path, index=False)
        print(f"\nMerged results saved to {out_path}")


if __name__ == "__main__":
    main()
