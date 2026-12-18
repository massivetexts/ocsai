"""Write the corrected Silvia et al. (2008) targets into the saved Ocsai 2 eval files (2026-12-18).

Run after fix_silvia_duplicates.py --write. Each data/results/ocsai2_*eval*.csv carries the test targets next
to the saved predictions; this replaces only the target columns (target, cluster_target, original_target) with
the corrected values from fix_silvia_duplicates_out/test_targets_old_new.csv, matched by (response, prompt,
language). Predictions, confidences and row order are unchanged. Originals go to
data/results/backup-2026-12-18-pre-silvia-dedup/, and inputs are always read from there once it exists, so the
script can be rerun. Not touched: the logprobs20 JSONL archives (their target is the fine-tuning JSONL label).

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/fix_silvia_results_targets.py [--write]
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from silvia_fix_impact import REPO, TT, corrected  # noqa: E402

RES = REPO / "data/results"
BACKUP = RES / "backup-2026-12-18-pre-silvia-dedup"


def main(write):
    tt = pd.read_csv(TT)
    src = BACKUP if BACKUP.exists() else RES
    files = sorted(p.name for p in src.glob("ocsai2_*eval*.csv"))
    for name in files:
        d = pd.read_csv(src / name)
        m = corrected(d, tt)
        assert len(m) == len(d) and m.cluster_target_new.notna().all(), name
        new = d.copy()
        changed = {}
        if "cluster_target" in d.columns:
            assert np.allclose(d.cluster_target, m.cluster_target_old), name
            new["cluster_target"] = m.cluster_target_new.values
        if "original_target" in d.columns:
            assert np.allclose(d.original_target, m.original_target_old), name
            new["original_target"] = m.original_target_new.values
        if "target" in d.columns:
            assert np.allclose(d.target, m.cluster_target_old), f"{name}: target is not the pooled target"
            new["target"] = m.cluster_target_new.values
        for c in ["target", "cluster_target", "original_target"]:
            if c in d.columns:
                changed[c] = int(((new[c] - d[c]).abs() > 1e-9).sum())
        print(f"{name}: {len(d):,} rows; changed {changed}")
        if write:
            BACKUP.mkdir(exist_ok=True)
            if not (BACKUP / name).exists():
                shutil.copy2(RES / name, BACKUP / name)
            new.to_csv(RES / name, index=False)
    if write:
        (BACKUP / "README.txt").write_text(
            "Eval files before the corrected Silvia et al. (2008) targets were written in, 2026-12-18. Only target,\n"
            "cluster_target and original_target differ. See reviews/ocsai2 paper repo: "
            "scripts/fix_silvia_results_targets.py\n")
        print(f"wrote {len(files)} files; originals in {BACKUP}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
