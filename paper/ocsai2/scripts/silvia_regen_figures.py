"""Regenerate the paper figures that the corrected Silvia et al. (2008) targets change (2026-12-18).

Each target-dependent figure script is run twice, in a fresh process each time:
  old: on a /tmp mirror of the data tree whose training CSVs and eval files point at the pre-fix backups
  new: on the corrected data
PNGs go to /tmp/silvia_figs/{old,new}/; nothing is written to the vault. The old render is compared
pixel by pixel with the image the paper links to (ocsai2-figures/), to confirm that the script reproduces
it, and the new render with the old one, to confirm that the data change moves it. Copying a new PNG into
the vault is a separate, manual step after looking at it (--copy NAME ...). With --csv, the new-mode
figure CSVs are written to figures/ (as the scripts normally do) and significance_tests.py is rerun.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/silvia_regen_figures.py [--csv] [--copy NAME ...]
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from matplotlib.image import imread

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
REPO = Path.home() / "workprojects/ocs/ocsai-py"
VAULT_FIG = Path.home() / "workspace/Obsidian Vault/Projects/ocs/ocsai2-figures"
OLD = Path("/tmp/ocsai_old_mirror")
TMP = Path("/tmp/silvia_figs")
BK = "backup-2026-12-18-pre-silvia-dedup"
# module -> PNG name in ocsai2-figures/
FIGS = {"make_language_gap": "language_gap.png",
        "make_perlang_training_data": "perlang_vs_training_data.png",
        "make_confidence_triage": "confidence_triage.png",
        "make_leakage_seen_unseen": "leakage_seen_unseen.png",
        "make_confidence_calibration": "confidence_calibration.png"}
# printed values before the fix, so make_perlang_training_data's check passes on the old data
OLD_TABLES = {"eng": (5701, .852, .842), "chi": (2433, .747, .728), "ger": (1885, .850, .846),
              "ita": (1229, .710, .706), "dut": (1089, .825, .825), "pol": (1081, .750, .738),
              "fre": (496, .806, .796), "rus": (245, .744, .756), "heb": (123, .701, .659),
              "ara": (113, .359, .347), "spa": (91, .640, .591)}

RUNNER = r"""
import sys, importlib
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
sys.path.insert(0, {fig!r})
name, repo, out_png, out_csv, old_tables = {name!r}, Path({repo!r}), Path({png!r}), {csv!r}, {tables!r}
mods = [importlib.import_module(n) for n in ["make_perlang_training_data", name]]
for m in mods:
    if hasattr(m, "REPO"):
        m.REPO = repo
    if hasattr(m, "RES"):
        m.RES = repo / "data/results"
mod = mods[-1]
mod.OUT_PNG = out_png
if out_csv and hasattr(mod, "OUT_CSV"):
    mod.OUT_CSV = Path(out_csv)
if old_tables:
    mods[0].TABLES = old_tables
mod.main()
"""


def build_old_mirror():
    if OLD.exists():
        shutil.rmtree(OLD)
    (OLD / "data").mkdir(parents=True)
    for p in (REPO / "data").iterdir():
        if p.name not in ("results", "training"):
            os.symlink(p, OLD / "data" / p.name)
    for sub in ["results", "training/ocsai2"]:
        src, dst = REPO / "data" / sub, OLD / "data" / sub
        dst.mkdir(parents=True)
        bk = src / BK
        for p in src.iterdir():
            os.symlink(bk / p.name if (bk / p.name).exists() else p, dst / p.name)
    for p in (REPO / "data/training").iterdir():
        if p.name != "ocsai2":
            os.symlink(p, OLD / "data/training" / p.name)


def render(mode, name, write_csv):
    out = TMP / mode
    out.mkdir(parents=True, exist_ok=True)
    csv = "" if (mode == "new" and write_csv) else str(out / f"{name}.csv")
    code = RUNNER.format(fig=str(FIG), name=name, repo=str(OLD if mode == "old" else REPO),
                         png=str(out / FIGS[name]), csv=csv, tables=OLD_TABLES if mode == "old" else None)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    (out / f"{name}.log").write_text(r.stdout + r.stderr)
    if r.returncode:
        print(f"{mode} {name}: FAILED, see {out / f'{name}.log'}")
        print(r.stderr[-1500:])
    return r.returncode == 0


def diff(a, b):
    if not (a.exists() and b.exists()):
        return "missing"
    x, y = imread(a), imread(b)
    if x.shape != y.shape:
        return f"size {x.shape[:2]} vs {y.shape[:2]}"
    d = np.abs(x.astype(float) - y.astype(float)).max(axis=-1) > 1 / 255
    return "identical" if not d.any() else f"{d.mean():.3%} of pixels differ"


def main(write_csv, copy):
    if copy:
        for c in copy:
            shutil.copy2(TMP / "new" / c, VAULT_FIG / c)
            print(f"copied {c} to {VAULT_FIG}")
        return
    build_old_mirror()
    for name, png in FIGS.items():
        ok = render("old", name, False) and render("new", name, write_csv)
        if ok:
            print(f"{png:32s} old render vs vault: {diff(TMP / 'old' / png, VAULT_FIG / png):28s} "
                  f"new vs old render: {diff(TMP / 'new' / png, TMP / 'old' / png)}")
    if write_csv:
        r = subprocess.run([sys.executable, str(FIG / "significance_tests.py")], capture_output=True, text=True,
                           cwd=FIG)
        (TMP / "new" / "significance_tests.log").write_text(r.stdout + r.stderr)
        print("significance_tests:", "ok" if r.returncode == 0 else r.stderr[-1500:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", action="store_true")
    ap.add_argument("--copy", nargs="*")
    a = ap.parse_args()
    main(a.csv, a.copy)
