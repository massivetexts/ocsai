#!/usr/bin/env python3
"""Attach dual-target summary metrics to an OCSAI 2 metadata JSON file."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import pandas as pd


def pearson_r(xs: pd.Series, ys: pd.Series) -> float:
    pairs = pd.DataFrame({"x": xs, "y": ys}).dropna()
    if len(pairs) < 3:
        raise ValueError("Need at least 3 paired rows to compute Pearson r")
    x = pairs["x"].astype(float)
    y = pairs["y"].astype(float)
    x_mean = x.mean()
    y_mean = y.mean()
    x_diff = x - x_mean
    y_diff = y - y_mean
    denom = math.sqrt(float((x_diff ** 2).sum()) * float((y_diff ** 2).sum()))
    if denom == 0:
        raise ValueError("Cannot compute Pearson r with zero variance")
    return float((x_diff * y_diff).sum() / denom)


def regression_metrics(targets: pd.Series, predictions: pd.Series) -> dict[str, float]:
    pairs = pd.DataFrame({"target": targets, "prediction": predictions}).dropna()
    if len(pairs) < 3:
        raise ValueError("Need at least 3 paired rows to compute regression metrics")
    diffs = pairs["target"] - pairs["prediction"]
    try:
        r = round(pearson_r(pairs["target"], pairs["prediction"]), 4)
    except ValueError:
        r = float("nan")
    return {
        "r": r,
        "rmse": round(math.sqrt(float((diffs ** 2).mean())), 4),
        "mae": round(float(diffs.abs().mean()), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Finalize OCSAI 2 eval metadata with dual-target metrics")
    parser.add_argument("--metadata", required=True, help="Path to eval metadata JSON")
    parser.add_argument("--dual-eval", required=True, help="Path to dual-target merged eval CSV")
    parser.add_argument(
        "--pred-col",
        default="",
        help="Prediction column to use. Defaults to weighted_prediction if present, else prediction.",
    )
    args = parser.parse_args()

    metadata_path = Path(args.metadata)
    dual_eval_path = Path(args.dual_eval)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {metadata_path}")
    if not dual_eval_path.exists():
        raise FileNotFoundError(f"Dual eval CSV not found: {dual_eval_path}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    dual_df = pd.read_csv(dual_eval_path)
    if args.pred_col:
        pred_col = args.pred_col
    elif "weighted_prediction" in dual_df.columns and dual_df["weighted_prediction"].notna().any():
        pred_col = "weighted_prediction"
    else:
        pred_col = "prediction"

    metadata["dual_target"] = {
        "vs_cluster_averaged": regression_metrics(dual_df["cluster_target"], dual_df[pred_col]),
        "vs_original_per_language": regression_metrics(dual_df["original_target"], dual_df[pred_col]),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Updated metadata: {metadata_path}")


if __name__ == "__main__":
    main()
