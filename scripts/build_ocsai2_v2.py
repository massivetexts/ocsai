"""Build Ocsai 2 data v2: v1 with the Dutch 'backstreen' item corrected to 'baksteen' (brick).

The four multiaut Dutch datasets spell the brick item 'backstreen'. Machine translation rendered it
'background' in every language, and since clusters are grouped by (type, prompt_eng, response_cluster),
the 2,859 Dutch brick responses were never pooled with other languages' brick responses.

v2 is a minimal diff of v1, so that models trained on each differ only by this fix:
- Dutch rows get the corrected prompt/question and the English brick row's prompt translations.
- Dutch rows whose response_cluster also occurs among other-language brick rows join that brick
  cluster (its id and its split); merged cluster targets are recomputed as in trainOcsai2.ipynb.
- final_sample rows and JSONL lines are regenerated only for affected clusters (any cluster that
  held Dutch brick rows in v1 or gained them in v2); every other row and JSONL line is copied
  unchanged from v1.

    uv run python scripts/build_ocsai2_v2.py
"""
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd

from ocsai.prompter import Ocsai2_Prompter

ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "training" / "ocsai2"
V2 = ROOT / "data" / "training" / "ocsai2_v2"
PROMPTS = ROOT / "data" / "translation" / "ocsai2_translated_prompts_and_questions.csv"
SEED = 20261202
OLD_PROMPT, NEW_PROMPT = "backstreen", "baksteen"
NEW_QUESTION = "Wat is een verrassend gebruik voor een BAKSTEEN?"
SPLITS = ["train", "val", "test"]


def recalculate_ratings(group):
    """Pooled rater-weighted mean and std, as in trainOcsai2.ipynb."""
    total = group.old_rater_count.sum()
    target = (group.old_target * group.old_rater_count).sum() / total
    var = 0
    for row in group[group.old_rater_count > 0].itertuples():
        if row.old_rater_count == 1 or pd.isna(row.old_rating_std):
            var += row.old_rater_count * (row.old_target - target) ** 2
        else:
            var += row.old_rater_count * (row.old_rating_std ** 2 + (row.old_target - target) ** 2)
    return pd.Series({"rater_count": total, "target": target,
                      "rating_std": np.sqrt(var / total) if total > 1 else np.nan})


def sample_from_cluster_group(g, alllangs):
    """Up to 15 original rows, plus up to 15 translated rows for train clusters (trainOcsai2.ipynb)."""
    n = min(15, len(g))
    base = {"type": g.type.iloc[0], "target": np.round(g.target.iloc[0], 1),
            "cluster_split": g.cluster_split.iloc[0]}
    rows = [{**base, "prompt": g.prompt.iloc[i], "question": g.question.iloc[i],
             "response": g.response.iloc[i], "language": g.language.iloc[i], "translated": False}
            for i in range(n)]
    if base["cluster_split"] == "train":
        perms = [(i, lang) for i in g.index for lang in alllangs]
        random.shuffle(perms)
        trans = []
        for i, lang in perms:
            if lang == g.language.iloc[0]:
                continue
            trans.append({**base, "prompt": g.at[i, "prompt_" + lang], "question": g.at[i, "question_" + lang],
                          "response": g.at[i, "response_" + lang], "language": lang, "translated": True})
            if len(trans) >= n:
                break
        rows += trans
    return pd.DataFrame(rows)


def add_split_variants(fs):
    """The three alternative split columns (trainOcsai2.ipynb)."""
    for col in ["cluster_notrans_split", "cluster_lang_fullmask_split", "cluster_lang_maskorig_split"]:
        fs[col] = fs.cluster_split.copy()
    fs.loc[fs.translated, "cluster_notrans_split"] = pd.NA
    masked = fs.language.isin(["fre", "rus", "ara", "heb", "spa"])
    train = fs.cluster_split == "train"
    fs.loc[masked & train, "cluster_lang_fullmask_split"] = pd.NA
    fs.loc[masked & train & ~fs.translated, "cluster_lang_maskorig_split"] = pd.NA
    return fs


def main():
    random.seed(SEED)
    V2.mkdir(parents=True, exist_ok=True)
    ns = pd.read_csv(V1 / "cluster_grouped_scores.csv", low_memory=False)
    fs = pd.read_csv(V1 / "ocsai2_final_sample.csv", low_memory=False)
    alllangs = [c.split("_")[1] for c in ns.columns if c.startswith("question_")]

    # 1. Correct the item and its translations
    dut = (ns.type == "uses") & (ns.language == "dut") & (ns.prompt == OLD_PROMPT)
    tp = pd.read_csv(PROMPTS, index_col=0)
    eng_brick = tp[(tp.type == "uses") & (tp.original_language == "eng") & (tp.original_prompt == "brick")].iloc[0]
    v1_clusters = set(ns.loc[dut, "final_cluster"].dropna())
    ns.loc[dut, ["prompt", "question"]] = [NEW_PROMPT, NEW_QUESTION]
    for lang in alllangs:
        ns.loc[dut, ["prompt_" + lang, "question_" + lang]] = [eng_brick["prompt_" + lang],
                                                                eng_brick["question_" + lang]]
    ns.loc[dut, ["prompt_dut", "question_dut"]] = [NEW_PROMPT, NEW_QUESTION]

    # 2. Merge Dutch clusters into other-language brick clusters with the same response_cluster
    brick = (ns.type == "uses") & (ns.prompt_eng == "brick") & ~dut
    rc_to_cluster = ns[brick].dropna(subset=["final_cluster"]).groupby("response_cluster").final_cluster.first()
    rc_to_split = ns[brick].dropna(subset=["final_cluster"]).groupby("response_cluster").cluster_split.first()
    ns.loc[dut, "prompt_eng"] = "brick"
    joins = dut & ns.response_cluster.isin(rc_to_cluster.index)
    ns["v1_final_cluster"], ns["v1_cluster_split"] = ns.final_cluster, ns.cluster_split
    ns.loc[joins, "final_cluster"] = ns.loc[joins, "response_cluster"].map(rc_to_cluster)
    ns.loc[joins, "cluster_split"] = ns.loc[joins, "response_cluster"].map(rc_to_split)
    merged = set(ns.loc[joins, "final_cluster"])
    scores = ns[ns.final_cluster.isin(merged)].groupby("final_cluster")[
        ["old_target", "old_rater_count", "old_rating_std"]].apply(recalculate_ratings)
    for col in ["rater_count", "target", "rating_std"]:
        idx = ns.final_cluster.isin(merged)
        ns.loc[idx, col] = ns.loc[idx, "final_cluster"].map(scores[col])
    affected = v1_clusters | merged
    print(f"Dutch rows fixed: {dut.sum():,}; joined brick clusters: {joins.sum():,} rows into "
          f"{len(merged):,} clusters; affected clusters: {len(affected):,}")
    ns.drop(columns=["v1_final_cluster", "v1_cluster_split"]).to_csv(V2 / "cluster_grouped_scores.csv", index=False)
    ns[dut][["type", "language", "response", "v1_final_cluster", "v1_cluster_split", "final_cluster",
             "cluster_split", "old_target", "target"]].to_csv(V2 / "dutch_brick_changes.csv", index=False)

    # 3. Regenerate final_sample rows for affected clusters only
    keep = ~fs.final_cluster.isin(affected)
    regen = (ns[ns.final_cluster.isin(affected)]
             .groupby("final_cluster", group_keys=True)
             .apply(lambda g: sample_from_cluster_group(g, alllangs), include_groups=False)
             .reset_index(level=0).reset_index(drop=True))
    regen = add_split_variants(regen)[fs.columns]
    fs2 = pd.concat([fs[keep], regen], ignore_index=True)
    fs2.to_csv(V2 / "ocsai2_final_sample.csv", index=False)
    print(f"final_sample: v1 {len(fs):,} rows, dropped {(~keep).sum():,}, regenerated {len(regen):,}, "
          f"v2 {len(fs2):,}")

    # 4. JSONL: copy v1 lines for unaffected rows, generate lines for regenerated rows
    prompter = Ocsai2_Prompter()
    for split in SPLITS:
        order = fs[fs.cluster_split == split].sample(frac=1, random_state=42)  # the notebook's export order
        lines = (V1 / f"cluster_split_v2_{split}_lg.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == len(order), split
        for row, line in zip(order.head(500).itertuples(), lines):  # alignment check
            assert f"RESPONSE: `{row.response}`" in json.loads(line)["messages"][1]["content"], (split, row)
        kept = [line for row, line in zip(order.itertuples(), lines) if row.final_cluster not in affected]
        new = regen[regen.cluster_split == split]
        new_lines = [json.dumps(prompter.prepare_example_from_series(r), ensure_ascii=False)
                     for _, r in new.iterrows()]
        out = kept + new_lines
        out = [out[i] for i in np.random.RandomState(42).permutation(len(out))]
        (V2 / f"cluster_split_v2_{split}_lg.jsonl").write_text("\n".join(out) + "\n", encoding="utf-8")
        print(f"{split}: v1 {len(lines):,} lines, kept {len(kept):,}, new {len(new_lines):,}, v2 {len(out):,}")


if __name__ == "__main__":
    main()
