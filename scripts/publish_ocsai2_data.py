# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow", "requests", "python-dotenv"]
# ///
"""Package the Ocsai 2 cross-lingual dataset and publish it to OSF.

    uv run scripts/publish_ocsai2_data.py build
    uv run scripts/publish_ocsai2_data.py osf --node czqgh [--overwrite] [--extra <folder> ...]

The data lives on OSF only (project czqgh). Without --node, `osf` creates a new private project.
Files that already exist on OSF are skipped unless --overwrite, which uploads a new version of each one
(OSF keeps the earlier versions as revisions). --extra uploads another folder under its own name, e.g.
the archived code: --extra data/release/ocsai2-code-osf/code. Folders are one level deep. Files already on
OSF with the same size and SHA-256 are skipped, and 5xx responses are retried up to 5 times with backoff.

Auth: OSF_TOKEN in ocsai-py/.env (osf.io/settings/tokens, scope osf.full_write).
"""
import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")  # OSF_TOKEN
SRC = ROOT / "data" / "training" / "ocsai2"
OUT = ROOT / "data" / "release" / "ocsai2-crosslingual"
CARD = Path(__file__).with_name("ocsai2_dataset_card.md")
SPLIT_NAMES = {"train": "train", "val": "validation", "test": "test"}


def build():
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "data").mkdir(parents=True)
    (OUT / "finetune").mkdir()

    # Paper splits: the exact rows behind the cluster_split_*_lg.jsonl fine-tuning files
    sample = pd.read_csv(SRC / "ocsai2_final_sample.csv", low_memory=False)
    for src_name, name in SPLIT_NAMES.items():
        part = sample[sample.cluster_split == src_name].reset_index(drop=True)
        part.to_parquet(OUT / "data" / f"{name}.parquet", index=False)
        print(f"{name}: {len(part):,} rows, {part.final_cluster.nunique():,} clusters")

    dual = pd.read_csv(SRC / "cluster_split_test_dual_targets.csv")
    assert len(dual) == (sample.cluster_split == "test").sum()
    dual.to_parquet(OUT / "data" / "test_dual_targets.parquet", index=False)

    # Every unique response, with all 11 translations; rows that never got a cluster are "unclustered"
    allr = pd.read_csv(SRC / "cluster_grouped_scores.csv", low_memory=False)
    allr["cluster_split"] = allr.cluster_split.fillna("unclustered")
    allr.to_parquet(OUT / "data" / "all_responses.parquet", index=False)
    print(f"all_responses: {len(allr):,} rows")

    write_finetune()

    shutil.copy2(CARD, OUT / "README.md")
    print(f"Wrote {OUT}")


# The JSONL files in SRC are the exact files the models were fine-tuned on, so they keep the labels from
# before the Silvia et al. (2008) duplicates were removed (2026-12-18; reviews/ocsai2
# scripts/fix_silvia_duplicates.py). The release copies get corrected labels: only the assistant turn
# changes, user turns stay byte-identical. Rows are mapped by replaying the notebook's shuffle
# (trainOcsai2.ipynb: df[df[col] == split].sample(frac=1, random_state=42)) on the pre-fix CSVs, and
# every line must match its row's response text and old label. finetune/silvia_label_changes.csv lists
# each changed line, so the as-trained files can be rebuilt from the release.
BACKUP = SRC / "backup-2026-12-18-pre-silvia-dedup"
CONDITIONS = ["cluster_split", "cluster_notrans_split", "cluster_lang_fullmask_split", "cluster_lang_maskorig_split"]


def _label(target):
    return f"{int(target * 10)}"  # Ocsai2_Prompter.craft_response


def _finetune_plan(old, new):
    """{jsonl name: (old rows, new rows)} in file line order."""
    plan = {}
    for size in ["sm", "lg"]:
        o, n = old[size], new[size]
        for col in CONDITIONS:
            for split in ["train", "val", "test"]:
                idx = o[o[col] == split].sample(frac=1, random_state=42).index
                plan[f"{col}_{split}_{size}.jsonl"] = (o.loc[idx], n.loc[idx])
    # Test-set variants with language names / no language line: line-aligned with cluster_split_test_lg
    for v in ["fullnames", "nolang"]:
        plan[f"cluster_split_test_lg_{v}.jsonl"] = plan["cluster_split_test_lg.jsonl"]
    # Production file (train + val + test): one shuffle of the whole sample
    idx = old["lg"].sample(frac=1, random_state=42).index
    plan["cluster_split_all_lg.jsonl"] = (old["lg"].loc[idx], new["lg"].loc[idx])
    return plan


def write_finetune():
    read = {"lg": "ocsai2_final_sample.csv", "sm": "training_model1_smalldata.csv"}
    old = {k: pd.read_csv(BACKUP / f, low_memory=False) for k, f in read.items()}
    new = {k: pd.read_csv(SRC / f, low_memory=False) for k, f in read.items()}
    for k in read:
        assert old[k].shape == new[k].shape and old[k].response.equals(new[k].response)
    plan = _finetune_plan(old, new)
    files = sorted(f.name for f in SRC.glob("*.jsonl"))
    assert sorted(plan) == files, set(plan) ^ set(files)

    changes = []
    for name in files:
        o, n = plan[name]
        lines = (SRC / name).read_text(encoding="utf-8").splitlines(keepends=True)
        assert len(lines) == len(o), (name, len(lines), len(o))
        out = []
        for i, (line, resp, t_old, t_new) in enumerate(zip(lines, o.response, o.target, n.target)):
            old_l, new_l = _label(t_old), _label(t_new)
            tail = f'"content": "{old_l}"}}]}}'
            body = line.rstrip("\n")
            assert body.endswith(tail), (name, i, body[-60:], old_l)
            assert f"RESPONSE: `{resp}`" in json.loads(body)["messages"][1]["content"], (name, i)
            if new_l != old_l:
                body = body[: -len(tail)] + f'"content": "{new_l}"}}]}}'
                changes.append({"file": name, "line": i + 1, "old_label": old_l, "new_label": new_l})
            out.append(body + line[len(line.rstrip("\n")):])
        (OUT / "finetune" / name).write_text("".join(out), encoding="utf-8")
        print(f"finetune/{name}: {len(lines):,} lines, {sum(c['file'] == name for c in changes):,} labels corrected")
    pd.DataFrame(changes).to_csv(OUT / "finetune" / "silvia_label_changes.csv", index=False)
    print(f"finetune/silvia_label_changes.csv: {len(changes):,} changed lines")


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _request(method, url, tries=5, wait=15, path=None, **kw):
    """requests call that retries 5xx responses and connection errors (wait 15, 30, 60, 120 s); a file
    `path` is reopened for each try."""
    import requests

    for i in range(tries):
        try:
            if path is None:
                r = requests.request(method, url, timeout=600, **kw)
            else:
                with open(path, "rb") as fh:
                    r = requests.request(method, url, data=fh, timeout=600, **kw)
            if r.status_code < 500:
                return r
            err = f"HTTP {r.status_code}"
        except (requests.ConnectionError, requests.Timeout) as e:
            err, r = repr(e), None
        if i == tries - 1:
            if r is None:
                raise RuntimeError(f"{method} {url}: {err} after {tries} tries")
            return r
        print(f"  {method} {url.split('?')[0]}: {err}, retry {i + 1}/{tries - 1} in {wait * 2 ** i}s", flush=True)
        time.sleep(wait * 2 ** i)


def push_osf(node, overwrite=False, extra=()):
    import requests

    token = os.environ["OSF_TOKEN"]
    auth = {"Authorization": f"Bearer {token}"}
    if node is None:
        body = {"data": {"type": "nodes", "attributes": {
            "title": "Ocsai 2: Cross-Lingual Originality Scoring Data",
            "category": "data",
            "description": "Cluster-aligned originality ratings across 11 languages, with the "
                           "train/validation/test splits used to train and evaluate Ocsai 2.",
            "public": False,
        }}}
        r = requests.post("https://api.osf.io/v2/nodes/", json=body,
                          headers={**auth, "Content-Type": "application/vnd.api+json"})
        r.raise_for_status()
        node = r.json()["data"]["id"]
        print(f"Created private OSF project {node}")

    base = f"https://files.osf.io/v1/resources/{node}/providers/osfstorage/"

    def listing(url):
        r = _request("GET", url, headers=auth)
        r.raise_for_status()
        return {d["attributes"]["name"]: d for d in r.json()["data"]}

    root = listing(base)
    folders = {}  # name -> (upload link, {child name: metadata})

    def folder(name):
        if name not in folders:
            if name in root and root[name]["attributes"]["kind"] == "folder":
                link = root[name]["links"]["upload"].split("?")[0]
                folders[name] = (link, listing(link))
            else:
                r = _request("PUT", base, params={"kind": "folder", "name": name}, headers=auth)
                r.raise_for_status()
                folders[name] = (r.json()["data"]["links"]["upload"].split("?")[0], {})  # drop its ?kind=file
        return folders[name]

    files = [(p, p.relative_to(OUT)) for p in sorted(OUT.rglob("*")) if p.is_file()]
    for e in map(Path, extra):
        files += [(p, Path(e.name) / p.relative_to(e)) for p in sorted(e.rglob("*")) if p.is_file()]
    assert all(len(rel.parts) <= 2 for _, rel in files), "OSF upload handles one folder level"

    for path, rel in files:
        target, existing = (base, root) if len(rel.parts) == 1 else folder(rel.parts[0])
        if rel.name in existing:
            meta = existing[rel.name]["attributes"]
            osf_sha = (meta.get("extra") or {}).get("hashes", {}).get("sha256")
            if meta["size"] == path.stat().st_size and osf_sha == _sha256(path):
                print(f"skip (already current): {rel}")
                continue
            if not overwrite:
                print(f"skip (exists): {rel}")
                continue
            url, params, action = existing[rel.name]["links"]["upload"].split("?")[0], {"kind": "file"}, "new version"
        else:
            url, params, action = target, {"kind": "file", "name": rel.name}, "uploaded"
        r = _request("PUT", url, path=path, params=params, headers=auth)
        r.raise_for_status()
        size = r.json()["data"]["attributes"].get("size")
        assert size in (None, path.stat().st_size), (rel, size, path.stat().st_size)
        print(f"{action}: {rel} ({path.stat().st_size:,} bytes)")
    print(f"https://osf.io/{node}/")
    (OUT.parent / "osf_node.json").write_text(json.dumps({"node": node}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "osf"])
    p.add_argument("--node", help="existing OSF node id, e.g. czqgh (default: create a new private project)")
    p.add_argument("--overwrite", action="store_true", help="upload a new version of files that already exist")
    p.add_argument("--extra", action="append", default=[], help="another folder to upload under its own name")
    a = p.parse_args()
    if a.command == "build":
        build()
    else:
        push_osf(a.node, a.overwrite, a.extra)
