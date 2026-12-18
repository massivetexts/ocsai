"""Remove the duplicate copies of Silvia et al. (2008) from the Ocsai 2 data (2026-12-18).

Problem. `combineDatasets.ipynb` concatenates every CSV in data/datasets/ (glob '*.csv'), including
h18.csv (Hass et al., 2018) and multiaut_english6.csv (Patterson et al.'s copy of Silvia et al., 2008).
Both carry the same ratings as setal08.csv. The notebook then groups identical responses
(language, type, question, prompt, fingerprint) and merges each group with
ocsai.data.preprocess.combine_dupes, which takes the rater_count-weighted mean target and SUMS
rater_count. Participants are prefixed by source, so the three copies of one Silvia participant look
like three different participants: their rows collapse into one response, but their judgments are
counted two or three times.

Fix. Recompute every merged response that contains an h18 or multiaut_english6 row with those rows
removed (keeping setal08), using the same combine_dupes and the same 0.1 rounding as the notebook,
then recompute the affected cluster targets with the notebook's recalculate_ratings. Clusters,
cluster ids, response ids, splits, sampled rows and response text are unchanged; no row moves between
splits.

Files rewritten (originals copied to data/training/ocsai2/backup-2026-12-18-pre-silvia-dedup/):
  data/training/ocsai2/cluster_grouped_scores.csv       (all_responses in the release)
  data/training/ocsai2/ocsai2_final_sample.csv          (train/validation/test in the release)
  data/training/ocsai2/cluster_split_test_dual_targets.csv
  data/training/ocsai2/training_model1_smalldata.csv
Not touched: the fine-tuning JSONL files (the exact inputs the trained models saw), data/ocsai-all.csv
and data/dedupe.csv (the Ocsai 1.5 dataset), and every saved prediction file in data/results/.

Run: uv run --project ~/workprojects/ocs/ocsai-py python scripts/fix_silvia_duplicates.py [--write]
Without --write it only checks the reproduction and reports what would change.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from ocsai.data.preprocess import combine_dupes, fingerprint_series

REPO = Path.home() / "workprojects/ocs/ocsai-py"
SRC = REPO / "data/training/ocsai2"
BACKUP = SRC / "backup-2026-12-18-pre-silvia-dedup"
OUT = Path(__file__).resolve().parent / "fix_silvia_duplicates_out"
DUP = {"h18", "multiaut_english6"}
GROUPCOLS = ["language", "type", "question", "prompt", "dupe_control"]
# Inputs are always the originals: the backup once it exists, so the script can be rerun
INP = BACKUP if BACKUP.exists() else SRC
FILES = ["cluster_grouped_scores.csv", "ocsai2_final_sample.csv", "cluster_split_test_dual_targets.csv",
         "training_model1_smalldata.csv"]


def recalculate_ratings(group):
    """Verbatim logic of trainOcsai2.ipynb cell 10 (cluster target, judgment count, pooled SD)."""
    total = group["rater_count"].sum()
    if total == 0:
        return pd.Series({"rater_count": 0, "target": np.nan, "rating_std": np.nan})
    new_target = (group["target"] * group["rater_count"]).sum() / total
    var = 0
    for _, row in group[group["rater_count"] > 0].iterrows():
        n_i, mean_i = row["rater_count"], row["target"]
        if n_i == 1 or pd.isna(row["rating_std"]):
            var += n_i * ((mean_i - new_target) ** 2)
        else:
            var += n_i * (row["rating_std"] ** 2 + (mean_i - new_target) ** 2)
    return pd.Series({"rater_count": total, "target": new_target,
                      "rating_std": np.sqrt(var / total) if total > 1 else np.nan})


def merged_rows(df):
    out = df.groupby(GROUPCOLS, as_index=False, sort=False).apply(combine_dupes)
    out = out.reset_index(drop=True)
    out["target"] = out.target.round(1)
    return out


def main(write):
    OUT.mkdir(exist_ok=True)
    # 1. Rebuild the notebook's pre-dedupe table and fingerprints (combineDatasets.ipynb cells 3, 14)
    a = pd.read_csv(REPO / "data/all_data.csv", low_memory=False)
    a["dupe_control"] = fingerprint_series(a.response)
    simple = a.language.isin(["chi", "heb", "ara"])
    a.loc[simple, "dupe_control"] = fingerprint_series(a.loc[simple, "response"], basic=True)
    a["_dup"] = a.src.isin(DUP)
    hit = a.groupby(GROUPCOLS, sort=False)._dup.transform("any")
    A = a[hit].drop(columns="_dup")
    print(f"all_data rows {len(a):,}; h18 {int((a.src == 'h18').sum()):,}, multiaut_english6 "
          f"{int((a.src == 'multiaut_english6').sum()):,}, setal08 {int((a.src == 'setal08').sum()):,}; "
          f"rows in affected response groups {len(A):,}")

    old = merged_rows(A)
    new = merged_rows(A[~A.src.isin(DUP)])
    key = GROUPCOLS
    m = old.merge(new, on=key, how="left", suffixes=("_old", ""), validate="1:1", indicator=True)
    assert (m._merge == "both").all(), "a response group consisted only of duplicate copies"

    # 2. Check reproduction against the cluster file, by response id
    cg = pd.read_csv(INP / "cluster_grouped_scores.csv", low_memory=False)
    ids = set(cg.id)
    found = m.id_old.isin(ids)
    print(f"affected merged responses {len(m):,}; found in cluster file by id {found.sum():,}")
    chk = cg.drop_duplicates("id").set_index("id").loc[m.id_old[found]]
    mf = m[found].reset_index(drop=True)
    rep = dict(target=np.allclose(chk.old_target.values, mf.target_old.values),
               rater_count=(chk.old_rater_count.values == mf.rater_count_old.values).all(),
               src=(chk.src.values == mf.src_old.values).all())
    print(f"reproduction of current values: {rep}")
    assert all(rep.values())
    if (~found).any():
        print("not in cluster file (never clustered or not in Ocsai 2):", int((~found).sum()))

    # 3. Patch the response-level rows of the cluster file
    upd = mf.set_index("id_old")
    rows = cg.id.isin(upd.index)
    u = upd.loc[cg.loc[rows, "id"]]
    same_resp = (u.response.values == cg.loc[rows, "response"].values)
    print(f"cluster-file rows patched {rows.sum():,}; most-common response text unchanged in "
          f"{same_resp.mean():.1%} (response text is kept as is: it is the translation join key)")
    before = cg.loc[rows, ["old_target", "old_rater_count"]].copy()
    cg_new = cg.copy()
    cg_new.loc[rows, "old_target"] = u.target.values
    cg_new.loc[rows, "old_rater_count"] = u.rater_count.values.astype(int)
    cg_new.loc[rows, "old_rating_std"] = u.rating_std.values
    cg_new.loc[rows, "src"] = u.src.values
    # Response ids stay as they were: they are the join key to data/ocsai-all.csv, the Ocsai 1.5 splits
    # and the saved predictions. Merged participants are named after that id, as combine_dupes does.
    cg_new.loc[rows, "participant"] = np.where(u.participant.str.startswith("COMBINED_"),
                                               "COMBINED_" + cg.loc[rows, "id"].astype(str).values,
                                               u.participant.values)
    cg_new.loc[rows, "participant_list"] = [str(list(x)) if not isinstance(x, str) else x
                                            for x in u.participant_list.values]
    cg_new.loc[rows, "response_num"] = u.response_num.values
    resp_moved = (cg_new.loc[rows, "old_target"] - before.old_target).abs() > 1e-9
    judg_drop = int((before.old_rater_count - cg_new.loc[rows, "old_rater_count"]).sum())
    print(f"response targets that change: {int(resp_moved.sum()):,} of {rows.sum():,}; "
          f"judgments removed from the cluster file: {judg_drop:,} "
          f"(of {int(cg.old_rater_count.sum()):,}, {judg_drop / cg.old_rater_count.sum():.1%})")

    # 4. Recompute cluster scores for affected clusters (trainOcsai2.ipynb cells 11, 22)
    aff = cg.loc[rows, "final_cluster"].dropna().unique()
    sub_old = cg[cg.final_cluster.isin(aff)]
    re_old = sub_old.rename(columns={"old_target": "target_", "old_rater_count": "rc_", "old_rating_std": "sd_"})
    re_old = re_old[["final_cluster", "target_", "rc_", "sd_"]].rename(
        columns={"target_": "target", "rc_": "rater_count", "sd_": "rating_std"})
    chk_c = re_old.groupby("final_cluster").apply(recalculate_ratings, include_groups=False)
    cur = cg[cg.final_cluster.isin(aff)].drop_duplicates("final_cluster").set_index("final_cluster")
    assert np.allclose(chk_c.target, cur.loc[chk_c.index, "target"]), "cluster target reproduction failed"
    assert (chk_c.rater_count == cur.loc[chk_c.index, "rater_count"]).all()
    sub_new = cg_new[cg_new.final_cluster.isin(aff)][["final_cluster", "old_target", "old_rater_count",
                                                      "old_rating_std"]]
    sub_new.columns = ["final_cluster", "target", "rater_count", "rating_std"]
    cs = sub_new.groupby("final_cluster").apply(recalculate_ratings, include_groups=False)
    for c in ["target", "rater_count", "rating_std"]:
        cg_new.loc[cg_new.final_cluster.isin(aff), c] = cg_new.loc[
            cg_new.final_cluster.isin(aff), "final_cluster"].map(cs[c]).values
    cmove = (cs.target - cur.loc[cs.index, "target"])
    split = cur.loc[cs.index, "cluster_split"]
    print(f"affected clusters {len(aff):,} (by split {split.value_counts().to_dict()}); cluster targets that "
          f"change {int((cmove.abs() > 1e-9).sum()):,}; mean |change| among those "
          f"{cmove[cmove.abs() > 1e-9].abs().mean():.3f}, max {cmove.abs().max():.3f}")

    # 5. Downstream files
    newt = cs.target
    changed_clusters = cmove.index[cmove.abs() > 1e-9]
    fs = pd.read_csv(INP / "ocsai2_final_sample.csv")
    sel = fs.final_cluster.isin(aff)
    ok = np.isclose(fs.loc[sel, "target"], np.round(cur.loc[fs.loc[sel, "final_cluster"], "target"].values, 1))
    print(f"final_sample targets reproduced as round(cluster target, 1): {ok.mean():.4%} of {sel.sum():,} rows "
          f"(mismatches are .x5 float rounding); max diff "
          f"{np.abs(fs.loc[sel, 'target'].values - cur.loc[fs.loc[sel, 'final_cluster'], 'target'].values).max():.3f}")
    assert ok.mean() > 0.999
    fs_new = fs.copy()
    csel = fs.final_cluster.isin(changed_clusters)
    fs_new.loc[csel, "target"] = np.round(fs.loc[csel, "final_cluster"].map(newt).values, 1)
    fs_moved = (fs_new.target - fs.target).abs() > 1e-9
    print("final_sample rows whose rounded target changes:",
          fs.assign(m=fs_moved).groupby("cluster_split").m.sum().to_dict())

    sm = pd.read_csv(INP / "training_model1_smalldata.csv")
    sm_new = sm.copy()
    ssel = sm.final_cluster.isin(changed_clusters)
    sm_new.loc[ssel, "target"] = np.round(sm.loc[ssel, "final_cluster"].map(newt).values, 1)

    dt = pd.read_csv(INP / "cluster_split_test_dual_targets.csv")
    dt_new = dt.copy()
    dsel = dt.final_cluster.isin(aff)
    tsel = dt.final_cluster.isin(changed_clusters)
    dt_new.loc[tsel, "cluster_target"] = np.round(dt.loc[tsel, "final_cluster"].map(newt).values, 1)
    dt_new.loc[dsel, "cluster_rater_count"] = dt.loc[dsel, "final_cluster"].map(cs.rater_count).astype(int).values
    dt_new.loc[dsel, "cluster_rating_std"] = dt.loc[dsel, "final_cluster"].map(cs.rating_std).values
    k = ["final_cluster", "prompt", "response", "language"]
    resp_new = cg_new.loc[rows, k + ["old_target", "old_rater_count", "old_rating_std"]].drop_duplicates(k)
    j = dt_new[k].merge(resp_new, on=k, how="left")
    hitr = j.old_target.notna().values
    dt_new.loc[hitr, "original_target"] = j.loc[hitr, "old_target"].values
    dt_new.loc[hitr, "original_rater_count"] = j.loc[hitr, "old_rater_count"].astype(int).values
    dt_new.loc[hitr, "original_rating_std"] = j.loc[hitr, "old_rating_std"].values
    for c in ["cluster_target", "original_target", "cluster_rater_count", "original_rater_count"]:
        d = (dt_new[c] - dt[c]).abs() > 1e-9
        print(f"test dual-target rows where {c} changes: {int(d.sum())}"
              + (f", mean |change| {(dt_new[c] - dt[c]).abs()[d].mean():.3f}" if d.any() else ""))

    summary = dict(all_data_rows_dropped=int(a.src.isin(DUP).sum()),
                   cluster_file_rows_patched=int(rows.sum()), cluster_file_rows_dropped=0,
                   judgments_removed=judg_drop, judgments_before=int(cg.old_rater_count.sum()),
                   response_targets_changed=int(resp_moved.sum()), clusters_affected=int(len(aff)),
                   cluster_targets_changed=int((cmove.abs() > 1e-9).sum()),
                   final_sample_rounded_targets_changed=fs.assign(m=fs_moved).groupby("cluster_split").m.sum()
                   .astype(int).to_dict())
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # per-test-row old/new targets, for the paper-number checks
    pd.DataFrame({"final_cluster": dt.final_cluster, "prompt": dt.prompt, "response": dt.response,
                  "language": dt.language, "cluster_target_old": dt.cluster_target,
                  "cluster_target_new": dt_new.cluster_target, "original_target_old": dt.original_target,
                  "original_target_new": dt_new.original_target,
                  "cluster_rater_count_old": dt.cluster_rater_count,
                  "cluster_rater_count_new": dt_new.cluster_rater_count}).to_csv(
        OUT / "test_targets_old_new.csv", index=False)
    print(json.dumps(summary, indent=2))

    if write:
        BACKUP.mkdir(exist_ok=True)
        for f in FILES:
            if not (BACKUP / f).exists():
                shutil.copy2(SRC / f, BACKUP / f)
        cg_new.to_csv(SRC / "cluster_grouped_scores.csv", index=False)
        fs_new.to_csv(SRC / "ocsai2_final_sample.csv", index=False)
        dt_new.to_csv(SRC / "cluster_split_test_dual_targets.csv", index=False)
        sm_new.to_csv(SRC / "training_model1_smalldata.csv", index=False)
        (BACKUP / "README.txt").write_text(
            "Originals before removing the h18 / multiaut_english6 copies of Silvia et al. (2008), 2026-12-18.\n"
            "See reviews/ocsai2 paper repo: scripts/fix_silvia_duplicates.py\n")
        print(f"wrote {', '.join(FILES)}; originals in {BACKUP}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(p.parse_args().write)
