# /// script
# requires-python = ">=3.10"
# dependencies = ["pandas", "pyarrow", "huggingface_hub>=0.25", "requests", "python-dotenv"]
# ///
"""Package the Ocsai 2 cross-lingual dataset and publish it to Hugging Face and/or OSF.

    uv run scripts/publish_ocsai2_data.py build
    uv run scripts/publish_ocsai2_data.py hf  [--repo massivetexts/ocsai2-crosslingual]  # private
    uv run scripts/publish_ocsai2_data.py osf [--node <id>]                               # private

Auth: `hf auth login` (or HF_TOKEN) for Hugging Face; OSF_TOKEN in ocsai-py/.env (osf.io/settings/tokens,
scope osf.full_write) for OSF. Both destinations are created private.
"""
import argparse
import json
import os
import shutil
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

    for f in sorted(SRC.glob("*.jsonl")):
        shutil.copy2(f, OUT / "finetune" / f.name)

    shutil.copy2(CARD, OUT / "README.md")
    print(f"Wrote {OUT}")


def push_hf(repo):
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=OUT, repo_id=repo, repo_type="dataset",
                      commit_message="Upload Ocsai 2 cross-lingual dataset")
    print(f"https://huggingface.co/datasets/{repo}")


def push_osf(node):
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
    folders = {}

    def folder_link(name):
        if name not in folders:
            r = requests.put(base, params={"kind": "folder", "name": name}, headers=auth)
            if r.status_code == 409:  # exists: look up its upload link
                listing = requests.get(base, headers=auth).json()["data"]
                match = next(d for d in listing if d["attributes"]["name"] == name)
                folders[name] = match["links"]["upload"].split("?")[0]
            else:
                r.raise_for_status()
                folders[name] = r.json()["data"]["links"]["upload"].split("?")[0]  # drop its ?kind=file
        return folders[name]

    for path in sorted(OUT.rglob("*")):
        if path.is_dir():
            continue
        rel = path.relative_to(OUT)
        target = base if len(rel.parts) == 1 else folder_link(rel.parts[0])
        with open(path, "rb") as fh:
            r = requests.put(target, params={"kind": "file", "name": path.name}, data=fh, headers=auth)
        if r.status_code == 409:  # re-runs don't overwrite; delete on OSF first to replace a file
            print(f"skip (exists): {rel}")
            continue
        r.raise_for_status()
        print(f"uploaded {rel}")
    print(f"https://osf.io/{node}/")
    (OUT.parent / "osf_node.json").write_text(json.dumps({"node": node}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["build", "hf", "osf"])
    p.add_argument("--repo", default="massivetexts/ocsai2-crosslingual")
    p.add_argument("--node", help="existing OSF node id (default: create a new private project)")
    a = p.parse_args()
    if a.command == "build":
        build()
    elif a.command == "hf":
        push_hf(a.repo)
    else:
        push_osf(a.node)
