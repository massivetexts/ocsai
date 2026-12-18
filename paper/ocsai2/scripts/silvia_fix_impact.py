"""Which paper numbers move after removing the duplicate Silvia et al. (2008) copies?

Run after scripts/fix_silvia_duplicates.py --write. Saved predictions are never modified: this
script builds a throwaway mirror of the parent repo under /tmp in which the dual-target eval files
carry the corrected targets (everything else is a symlink to the real file), points the paper's
figure scripts at it, and writes their CSVs to scripts/silvia_fix_impact_out/ (PNGs to /tmp). It
also rescores every saved Ocsai 2 eval file (r, RMSE, MAE) against old and corrected targets.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/silvia_fix_impact.py
"""

import importlib
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "figures"
REPO = Path.home() / "workprojects/ocs/ocsai-py"
MIRROR = Path("/tmp/ocsai_silvia_mirror")
OUT = HERE / "silvia_fix_impact_out"
OUT.mkdir(exist_ok=True)
TT = HERE / "fix_silvia_duplicates_out/test_targets_old_new.csv"
# Saved eval files as they were before the fix (fix_silvia_results_targets.py backs them up there)
RES_OLD = REPO / "data/results/backup-2026-12-18-pre-silvia-dedup"
RES_OLD = RES_OLD if RES_OLD.exists() else REPO / "data/results"


def key_frame(up):
    resp = up.str.extract(r"RESPONSE: `(.*?)`(?:\n\n## Details|\s*$)", flags=re.S)[0]
    prm = up.str.extract(r"PROMPT: (.*?)\n")[0]
    return resp, prm


def corrected(df, tt):
    """Attach old/new targets to an eval frame by (response, prompt, language)."""
    df = df.copy()
    df["language"] = df.language.astype(str)
    df["_resp"], df["_prm"] = key_frame(df.user_prompt)
    t = tt.rename(columns={"response": "_resp", "prompt": "_prm"}).drop_duplicates(["_resp", "_prm", "language"])
    m = df.merge(t, on=["_resp", "_prm", "language"], how="left", validate="m:1")
    miss = m.cluster_target_new.isna()
    if miss.any():  # e.g. the no-language run has no PROMPT/LANGUAGE lines in some formats: match on response+prompt
        t2 = t.drop_duplicates(["_resp", "_prm"]).drop(columns="language")
        alt = df.loc[miss.values].merge(t2, on=["_resp", "_prm"], how="left")
        for c in t2.columns:
            if c not in ("_resp", "_prm"):
                m.loc[miss, c] = alt[c].values
    return m


def build_mirror(tt):
    if MIRROR.exists():
        shutil.rmtree(MIRROR)
    (MIRROR / "data/results").mkdir(parents=True)
    for p in (REPO / "data").iterdir():
        if p.name != "results":
            os.symlink(p, MIRROR / "data" / p.name)
    for p in (REPO / "data/results").iterdir():
        dst = MIRROR / "data/results" / p.name
        if p.name.startswith("ocsai2_lg_") and p.name.endswith(".csv") and "dual_eval" in p.name:
            m = corrected(pd.read_csv(RES_OLD / p.name), tt)
            assert m.cluster_target_new.notna().all()
            d = pd.read_csv(RES_OLD / p.name)
            assert np.allclose(d.cluster_target, m.cluster_target_old) and np.allclose(d.original_target,
                                                                                       m.original_target_old)
            d["cluster_target"] = m.cluster_target_new.values
            d["original_target"] = m.original_target_new.values
            d["target"] = m.cluster_target_new.values
            d.to_csv(dst, index=False)
        else:
            os.symlink(p, dst)


def metrics(y, p):
    e = p - y
    return y.corr(p), math.sqrt((e ** 2).mean()), e.abs().mean()


def rescore_all(tt):
    rows = []
    for p in sorted(RES_OLD.glob("ocsai2_*eval*.csv")):
        d = pd.read_csv(p)
        m = corrected(d, tt)
        if m.cluster_target_new.isna().any():
            print(f"{p.name}: {int(m.cluster_target_new.isna().sum())} rows unmatched, skipped")
            m = m[m.cluster_target_new.notna()]
        for pc in [c for c in ["prediction", "weighted_prediction"] if c in d.columns]:
            ok = m[pc].notna()
            for tl in ["cluster", "original"]:
                if tl == "original" and "original_target" not in d.columns:
                    continue
                ro, so, ao = metrics(m.loc[ok, f"{tl}_target_old"], m.loc[ok, pc])
                rn, sn, an = metrics(m.loc[ok, f"{tl}_target_new"], m.loc[ok, pc])
                rows.append(dict(file=p.name, pred=pc, target=tl, n=int(ok.sum()), r_old=ro, r_new=rn,
                                 rmse_old=so, rmse_new=sn, mae_old=ao, mae_new=an))
    R = pd.DataFrame(rows)
    for c in ["r", "rmse", "mae"]:
        R[f"{c}_changes_at_3dp"] = R[f"{c}_old"].round(3) != R[f"{c}_new"].round(3)
    R.round(5).to_csv(OUT / "rescored_eval_files.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(R.round(4).to_string(index=False))


def run_figures():
    sys.path.insert(0, str(FIG))
    import matplotlib
    matplotlib.use("Agg")

    def patch(name):
        mod = importlib.import_module(name)
        for attr in ["REPO"]:
            if hasattr(mod, attr):
                setattr(mod, attr, MIRROR)
        if hasattr(mod, "RES"):
            mod.RES = MIRROR / "data/results"
        if hasattr(mod, "OUT_PNG"):
            mod.OUT_PNG = Path("/tmp") / f"silvia_{name}.png"
        if hasattr(mod, "OUT_CSV"):
            mod.OUT_CSV = OUT / Path(mod.OUT_CSV).name
        return mod

    # significance_tests is imported last: on import it resets the other modules' B and rng
    for name in ["make_language_gap", "make_perlang_training_data", "make_leakage_seen_unseen",
                 "make_confidence_triage"]:
        patch(name)
    # make_perlang_training_data asserts its r values against the printed Tables 9 and 11; record the
    # old printed values and swap in the corrected ones so the script runs (differences are reported)
    pl = sys.modules["make_perlang_training_data"]
    d = pd.read_csv(MIRROR / "data/results/ocsai2_lg_41mini_dual_eval_weighted5.csv")
    print("\nPer-language r, w@5 (printed Tables 9/11 -> corrected):")
    for lang, g in d.groupby("language"):
        n, tc, to = pl.TABLES[lang]
        rc = round(g.weighted_prediction.corr(g.cluster_target), 3)
        ro = round(g.weighted_prediction.corr(g.original_target), 3)
        print(f"  {lang}: n {n}; pooled {tc} -> {rc}{' *' if rc != tc else ''}; original {to} -> {ro}"
              f"{' *' if ro != to else ''}")
        pl.TABLES[lang] = (n, rc, ro)
    # make_confidence_triage imported load() from make_perlang_training_data, which now reads the mirror
    for name in ["make_language_gap", "make_perlang_training_data", "make_leakage_seen_unseen",
                 "make_confidence_triage"]:
        print(f"\n######## {name}")
        sys.modules[name].main()
    print("\n######## significance_tests")
    st = patch("significance_tests")
    st.language_gap()
    st.leakage()
    pd.DataFrame(st.rows).round(5).to_csv(st.OUT_CSV, index=False)


def compare_csvs():
    print("\n######## old vs corrected figure CSVs (numeric cells that change at 3 decimals)")
    for new in sorted(OUT.glob("*_results.csv")) + [OUT / "perlang_vs_training_data.csv"]:
        old = FIG / new.name
        if not old.exists() or not new.exists():
            continue
        a, b = pd.read_csv(old), pd.read_csv(new)
        if a.shape != b.shape:
            print(f"{new.name}: shape {a.shape} -> {b.shape}")
            continue
        num = a.select_dtypes("number").columns
        diff = (a[num].round(3) != b[num].round(3)) & ~(a[num].isna() & b[num].isna())
        idx = diff.any(axis=1)
        print(f"\n{new.name}: {int(idx.sum())} of {len(a)} rows change")
        if idx.any():
            lab = a.select_dtypes(exclude="number")
            show = pd.concat([lab[idx], a.loc[idx, num].round(3).add_suffix("_old"),
                              b.loc[idx, num].round(3).add_suffix("_new")], axis=1)
            with pd.option_context("display.width", 300, "display.max_columns", 40, "display.max_colwidth", 70):
                print(show.to_string(index=False))


def main():
    tt = pd.read_csv(TT)
    moved = (tt.cluster_target_new - tt.cluster_target_old).abs() > 1e-9
    om = (tt.original_target_new - tt.original_target_old).abs() > 1e-9
    print(f"test rows: pooled target moves {int(moved.sum())} (mean |change| "
          f"{(tt.cluster_target_new - tt.cluster_target_old).abs()[moved].mean():.3f}, max "
          f"{(tt.cluster_target_new - tt.cluster_target_old).abs().max():.2f}); original target moves {int(om.sum())}; "
          f"pooled differs from original (>0.001): old {int(((tt.cluster_target_old -
                                                              tt.original_target_old).abs() > .001).sum())}, "
          f"new {int(((tt.cluster_target_new - tt.original_target_new).abs() > .001).sum())}")
    build_mirror(tt)
    rescore_all(tt)
    run_figures()
    compare_csvs()


if __name__ == "__main__":
    main()
