"""Seen/unseen audit of each external dataset against each model's training data.

For every dataset and model this reports
  - task_seen: is the task type among the model's trained task types
  - lang_seen: is the language among the model's trained languages
  - item_seen: share of rows whose item (prompt word) appears as a trained prompt for the same task
  - resp_any: share of responses whose normalised text appears anywhere in the training responses
  - resp_long: same, restricted to responses of >= 8 words (short responses collide by chance)
  - resp_same_item: share whose (normalised item, normalised response) pair is in training
Training corpora:
  Ocsai 1 (T5): gt_main2 train split from ocsai-local/archive/splits (read-only)
  Ocsai 1.5/1.6: data/all_data.csv (every split, so 'seen' is conservative)
  Ocsai 2: data/training/ocsai2/cluster_split_train_lg.jsonl + cluster_split_val_lg.jsonl
"""
import json
import re
import tarfile
from pathlib import Path

import pandas as pd

from common import DATA_ROOT, PREP, norm_text

T5_SPLITS = Path.home() / "workprojects/ocs/ocsai-local/archive/splits/gt_main2.tar.gz"

TRAINED_TASKS = {
    "ocsai1_t5": {"uses"},
    "ocsai1.6": {"uses", "instances", "consequences", "metaphors", "completion"},
    "ocsai2": {"uses", "instances", "consequences", "metaphors", "completion"},
}
OCSAI_LANGS = {"eng", "spa", "fre", "ger", "ita", "dut", "pol", "rus", "ara", "chi", "heb"}
TRAINED_LANGS = {"ocsai1_t5": {"eng"}, "ocsai1.6": OCSAI_LANGS, "ocsai2": OCSAI_LANGS}


def load_t5():
    rows = []
    with tarfile.open(T5_SPLITS) as t:
        for f in t:
            if f.name.startswith("data/gt_main2/train/") and f.name.endswith(".json"):
                r = json.load(t.extractfile(f))
                rows.append(("uses", r["prompt"], r["response"], r.get("src")))
    return pd.DataFrame(rows, columns=["task", "item", "response", "src"])


def load_15():
    a = pd.read_csv(DATA_ROOT / "all_data.csv", usecols=["type", "prompt", "response", "src", "question"])
    return a.rename(columns={"type": "task", "prompt": "item"})


def load_2():
    rows = []
    for split in ["train", "val"]:
        for line in open(DATA_ROOT / "training/ocsai2" / f"cluster_split_{split}_lg.jsonl"):
            m = json.loads(line)["messages"][1]["content"]
            f = dict(re.findall(r"^(TASK|PROMPT|TASK QUESTION|LANGUAGE): (.*)$", m, flags=re.M))
            resp = re.search(r"RESPONSE: `(.*)`", m, flags=re.S)
            rows.append((f.get("TASK"), f.get("PROMPT"), resp.group(1) if resp else ""))
    return pd.DataFrame(rows, columns=["task", "item", "response"])


def audit(ext, train, model):
    train = train.assign(nr=train.response.map(norm_text), ni=train["item"].map(norm_text))
    resp_set = set(train.nr)
    pair_set = set(zip(train.ni, train.nr))
    task_items = train.dropna(subset=["task"]).groupby("task").ni.agg(set).to_dict()
    all_items = set(train.ni)
    out = []
    for ds, g in ext.groupby("dataset"):
        nr = g.response.map(norm_text)
        ni = g["item"].map(norm_text)
        nwords = nr.str.split().str.len()
        task = g.task.iloc[0]
        items_for_task = task_items.get(task, set())
        out.append(dict(
            dataset=ds, model=model, task=task, language=g.language.iloc[0], n=len(g),
            task_seen=task in TRAINED_TASKS[model], lang_seen=g.language.iloc[0] in TRAINED_LANGS[model],
            item_seen_task=ni.isin(items_for_task).mean(), item_seen_any=ni.isin(all_items).mean(),
            resp_any=nr.isin(resp_set).mean(),
            resp_long=nr[nwords >= 8].isin(resp_set).mean() if (nwords >= 8).any() else float("nan"),
            n_long=int((nwords >= 8).sum()),
            resp_same_item=pd.Series(list(zip(ni, nr))).isin(pair_set).mean()))
    return pd.DataFrame(out)


def main():
    ext = pd.read_csv(PREP / "unseen_items.csv")
    res = pd.concat([audit(ext, load_t5(), "ocsai1_t5"), audit(ext, load_15(), "ocsai1.6"),
                     audit(ext, load_2(), "ocsai2")])
    res.to_csv(PREP / "overlap_audit.csv", index=False)
    pd.set_option("display.width", 250, "display.max_rows", 200)
    cols = ["dataset", "model", "task_seen", "lang_seen", "item_seen_task", "resp_any", "resp_long",
            "n_long", "resp_same_item"]
    print(res[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
