"""Confidence calibration: bin OCSAI 2 (4.1-mini) predictions by confidence quintile,
plot mean absolute error against bin midpoint to illustrate that higher confidence
corresponds to lower error — the empirical case for weighted probabilistic scoring.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path.home() / "workprojects/ocs/ocsai-py"
OUT_PNG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures/confidence_calibration.png"


def main():
    df = pd.read_csv(REPO / "data/results/ocsai2_lg_41mini_eval_weighted5.csv")
    df = df.dropna(subset=["target", "weighted_prediction", "confidence"])
    df["abs_err"] = (df["target"] - df["weighted_prediction"]).abs()

    # Bin by confidence into 10 quantile bins
    df["conf_bin"] = pd.qcut(df["confidence"], q=10, duplicates="drop")
    binned = df.groupby("conf_bin", observed=True).agg(
        n=("abs_err", "count"),
        mae=("abs_err", "mean"),
        rmse=("abs_err", lambda x: np.sqrt((x ** 2).mean())),
        conf=("confidence", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(binned["conf"], binned["mae"], marker="o", color="#1f4e79", linewidth=2,
            label="Mean absolute error")
    ax.plot(binned["conf"], binned["rmse"], marker="s", color="#9ec5e8", linewidth=2,
            linestyle="--", label="Root mean squared error")

    ax.set_xlabel("Model confidence (top-token probability), binned into deciles")
    ax.set_ylabel("Prediction error vs. human rating")
    ax.set_title("OCSAI 2 (GPT-4.1-mini, weighted@5): error decreases as confidence rises")
    ax.set_ylim(0, max(binned["rmse"].max(), binned["mae"].max()) * 1.1)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")

    # Annotate first/last bin sample sizes
    ax.annotate(f"n={binned['n'].iloc[0]:,}", xy=(binned["conf"].iloc[0], binned["mae"].iloc[0]),
                xytext=(8, 8), textcoords="offset points", fontsize=8, color="gray")
    ax.annotate(f"n={binned['n'].iloc[-1]:,}", xy=(binned["conf"].iloc[-1], binned["mae"].iloc[-1]),
                xytext=(-25, 10), textcoords="offset points", fontsize=8, color="gray")

    plt.tight_layout()
    out = OUT_PNG
    plt.savefig(out, dpi=180, bbox_inches="tight")
    print(f"wrote {out}")
    print()
    print("Bin summary:")
    print(binned.to_string(index=False))


if __name__ == "__main__":
    main()
