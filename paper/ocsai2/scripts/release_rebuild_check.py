"""Compare the rebuilt Ocsai 2 release (Silvia-corrected) against the Nov 3 build that is on OSF (2026-12-18).

Old build (the OSF upload of 2026-11-03, moved aside, not deleted):
    ocsai-py/data/release/ocsai2-crosslingual-2026-11-03-pre-silvia/
New build: ocsai-py/data/release/ocsai2-crosslingual/ (publish_ocsai2_data.py build)

Run: uv run --project ~/workprojects/ocs/ocsai-py --with pyarrow python scripts/release_rebuild_check.py
Writes scripts/release_rebuild_out/{file_compare.csv,check_log.txt}.
"""
import json
from pathlib import Path

import pandas as pd

REL = Path.home() / "workprojects/ocs/ocsai-py/data/release"
OLD, NEW = REL / "ocsai2-crosslingual-2026-11-03-pre-silvia", REL / "ocsai2-crosslingual"
OUT = Path(__file__).resolve().parent / "release_rebuild_out"
OUT.mkdir(exist_ok=True)
log = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    log.append(s)


def nrows(p):
    if p.suffix == ".parquet":
        return len(pd.read_parquet(p))
    if p.suffix in (".jsonl", ".csv"):
        n = sum(1 for _ in open(p, encoding="utf-8"))
        return n - 1 if p.suffix == ".csv" else n
    return None


# 1. File inventory
rows = []
for rel in sorted({p.relative_to(OLD) for p in OLD.rglob("*") if p.is_file()} |
                  {p.relative_to(NEW) for p in NEW.rglob("*") if p.is_file()}):
    o, n = OLD / rel, NEW / rel
    r = {"file": str(rel)}
    r["status"] = "added" if not o.exists() else "removed" if not n.exists() else (
        "identical" if o.read_bytes() == n.read_bytes() else "replaced")
    r["old_bytes"] = o.stat().st_size if o.exists() else None
    r["new_bytes"] = n.stat().st_size if n.exists() else None
    r["old_rows"] = nrows(o) if o.exists() else None
    r["new_rows"] = nrows(n) if n.exists() else None
    rows.append(r)
fc = pd.DataFrame(rows)
fc.to_csv(OUT / "file_compare.csv", index=False)
say(fc.status.value_counts().to_dict())
say(f"total bytes old {fc.old_bytes.sum():,.0f}  new {fc.new_bytes.sum():,.0f}")

# 2. Parquet tables: same rows/keys, which targets changed
for name, key_t in [("train", "target"), ("validation", "target"), ("test", "target")]:
    o, n = pd.read_parquet(OLD / f"data/{name}.parquet"), pd.read_parquet(NEW / f"data/{name}.parquet")
    same = o.drop(columns="target").equals(n.drop(columns="target"))
    ch = (o.target != n.target)
    say(f"{name}: {len(n):,} rows, non-target columns identical={same}, targets changed {ch.sum():,} "
        f"(mean |d| {(o.target - n.target).abs()[ch].mean():.3f}, max {(o.target - n.target).abs().max():.2f})")

o, n = pd.read_parquet(OLD / "data/test_dual_targets.parquet"), pd.read_parquet(NEW / "data/test_dual_targets.parquet")
for c in o.columns:
    d = ~((o[c] == n[c]) | (o[c].isna() & n[c].isna()))
    if d.any():
        say(f"test_dual_targets.{c}: {d.sum():,} rows change")
say(f"test_dual_targets rows where cluster != original target: old {(o.cluster_target != o.original_target).sum():,}"
    f", new {(n.cluster_target != n.original_target).sum():,}")

o, n = pd.read_parquet(OLD / "data/all_responses.parquet"), pd.read_parquet(NEW / "data/all_responses.parquet")
say(f"all_responses: {len(n):,} rows, unclustered {(n.cluster_split == 'unclustered').sum():,}")
for c in o.columns:
    d = ~((o[c] == n[c]) | (o[c].isna() & n[c].isna()))
    if d.any():
        say(f"all_responses.{c}: {d.sum():,} rows change")
say(f"judgments (sum old_rater_count over unique responses): old {o.old_rater_count.sum():,.0f} new {n.old_rater_count.sum():,.0f}"
    f" removed {o.old_rater_count.sum() - n.old_rater_count.sum():,.0f}")
for col in ["src", "participant", "participant_list", "id"]:
    hits = {k: int(o[col].astype(str).str.contains(k).sum()) for k in ["h18", "english6"]}
    hits_n = {k: int(n[col].astype(str).str.contains(k).sum()) for k in ["h18", "english6"]}
    say(f"  '{col}' mentions old {hits} new {hits_n}")
c = n[n.final_cluster == 27783]
say(f"cluster 27783 (stool): target {c.target.iloc[0]:.2f}, judgments {c.old_rater_count.sum():.0f} "
    f"(cluster rater_count {c.rater_count.iloc[0]:.0f}); old target {o[o.final_cluster == 27783].target.iloc[0]:.2f}")
c = n[n.final_cluster == 56794]
say(f"cluster 56794 (toothpick): target {c.target.iloc[0]:.2f}, rater_count {c.rater_count.iloc[0]:.0f}")

# 3. Finetune: user turns byte-identical, only assistant labels differ
tot = 0
for p in sorted((NEW / "finetune").glob("*.jsonl")):
    a = (OLD / "finetune" / p.name).read_text(encoding="utf-8").splitlines()
    b = p.read_text(encoding="utf-8").splitlines()
    assert len(a) == len(b)
    diff = 0
    for x, y in zip(a, b):
        if x != y:
            jx, jy = json.loads(x), json.loads(y)
            assert jx["messages"][:2] == jy["messages"][:2] and x.rsplit('"content"', 1)[0] == y.rsplit('"content"', 1)[0]
            diff += 1
    tot += diff
lc = pd.read_csv(NEW / "finetune/silvia_label_changes.csv")
say(f"finetune: {tot:,} lines differ, all in the assistant label only; silvia_label_changes.csv has {len(lc):,}")
say(f"label shift: {(lc.new_label - lc.old_label).describe().round(2).to_dict()}")
(OUT / "check_log.txt").write_text("\n".join(log) + "\n")
