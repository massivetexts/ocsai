---
pretty_name: Ocsai 2 Cross-Lingual Originality Scoring
language: [ar, zh, nl, en, fr, de, he, it, pl, ru, es]
task_categories: [text-classification]
tags: [creativity, divergent-thinking, alternate-uses-task, originality, psychology]
size_categories: [100K<n<1M]
configs:
  - config_name: default
    data_files:
      - {split: train, path: data/train.parquet}
      - {split: validation, path: data/validation.parquet}
      - {split: test, path: data/test.parquet}
  - config_name: test_dual_targets
    data_files:
      - {split: test, path: data/test_dual_targets.parquet}
  - config_name: all_responses
    data_files:
      - {split: train, path: data/all_responses.parquet}
---

# Ocsai 2 Cross-Lingual Originality Scoring

Human-rated originality scores for responses to divergent thinking tasks in 11 languages, aligned
across languages. This is the data used to train and evaluate Ocsai 2 (Organisciak et al., in prep).

Each response was translated to English, embedded with `nomic-embed-text-v2-moe`, and clustered
(HDBSCAN single-linkage tree, distance threshold 0.24) with other responses expressing the same idea
in any language. Each cluster gets one target: the rater-weighted mean of its members' original scores.
Train, validation, and test are split **by cluster**, so no phrasing of a test idea, in any language,
appears in training (within the limits of the clustering; see Known issues).

Scores are on a 1 to 5 scale.

## Configs

| Config | Split | Rows | What it is |
|---|---|---|---|
| `default` | train | 155,612 | The Ocsai 2 training set: 77,806 original responses + 77,806 synthetic translations (`translated=True`) |
| `default` | validation | 4,744 | Original-language responses only |
| `default` | test | 14,486 | Original-language responses only. The paper's reported results use this set. |
| `test_dual_targets` | test | 14,486 | Same test rows with both the cluster target and the original per-language target |
| `all_responses` | train | 101,082 | Every unique response with cluster id, both targets, and translations into all 11 languages |

`finetune/` holds the chat-format JSONL files used for OpenAI fine-tuning, for all four
experimental conditions (`cluster_split`, `cluster_notrans_split`, `cluster_lang_fullmask_split`,
`cluster_lang_maskorig_split`) in small (`_sm`) and full (`_lg`) sizes. The assistant turn is the
score times 10 as a single integer token (e.g., `32` = 3.2).
**`cluster_split_all_lg.jsonl` includes the validation and test rows** (it trained the production
`ocsai2` model); don't evaluate a model fine-tuned on it against `test`.

## Columns

**default**

| Column | Description |
|---|---|
| `final_cluster` | Semantic cluster id |
| `type` | Task type: `uses`, `instances`, `consequences`, `completion`, `metaphors` |
| `prompt`, `question` | The item (e.g., `paperclip`) and the full question, in `language` |
| `response` | The participant's response (or its synthetic translation when `translated`) |
| `language` | ISO 639-2 code: ara, chi, dut, eng, fre, ger, heb, ita, pol, rus, spa |
| `target` | Cluster-level originality score (training target) |
| `translated` | True for synthetic translations (train only) |
| `cluster_split` | train / val / test |
| `cluster_notrans_split`, `cluster_lang_fullmask_split`, `cluster_lang_maskorig_split` | Split assignment for the ablation conditions; null = excluded from that condition |

**test_dual_targets** adds `cluster_target`, `original_target`, `cluster_rater_count`,
`original_rater_count`, and the matching rating standard deviations.

**all_responses** uses `old_target` / `old_rater_count` for the original per-language score and
`target` / `rater_count` for the cluster score. `response_<lang>` and `prompt_<lang>` /
`question_<lang>` hold machine translations (GPT-4o-mini). `src` names the contributing study.
`cluster_split` is `unclustered` for 2,615 responses that were never clustered and were not used.

## Usage

```python
from datasets import load_dataset

ds = load_dataset("massivetexts/ocsai2-crosslingual")          # train / validation / test
test = ds["test"].to_pandas()
print(test.groupby("language").target.describe())

# Original per-language targets alongside cluster targets
dual = load_dataset("massivetexts/ocsai2-crosslingual", "test_dual_targets", split="test").to_pandas()
print(dual[["cluster_target", "original_target"]].corr())
```

Evaluating your own scorer the way the paper does:

```python
from scipy.stats import pearsonr

test = load_dataset("massivetexts/ocsai2-crosslingual", split="test").to_pandas()
test["pred"] = my_scorer(test)          # returns a 1-5 score per row

print("overall r =", pearsonr(test.pred, test.target)[0])
print(test.groupby("language").apply(lambda g: pearsonr(g.pred, g.target)[0]))
```

Only use `train` for anything that learns from labels, including few-shot examples. Clusters in
`validation` and `test` are unseen ideas.

Looking up every response that shares an idea:

```python
allr = load_dataset("massivetexts/ocsai2-crosslingual", "all_responses", split="train").to_pandas()
c = allr.loc[(allr.response == "tandenstoker") & (allr.prompt == "paperclip"), "final_cluster"].iloc[0]
print(allr[allr.final_cluster == c][["language", "response", "response_eng", "old_target", "old_rater_count", "target"]])
```

## Known issues

- **Translation errors move responses into the wrong cluster.** Clustering runs on English
  translations, and very short responses are the most error-prone. For example, the Dutch paperclip
  responses *pieper* and *staal* were translated as "key" and joined the *sleutel* / *key* / *chiave*
  cluster.
- **The threshold under-merges some paraphrases.** "Pick a lock", "open a lock", and "unlock a
  door" (paperclip) sit in separate clusters with different targets, and some lock-related
  singletons fall in test while related clusters are in train. The cluster split reduces fuzzy
  leakage substantially but does not eliminate it.
- **Rater counts vary by an order of magnitude across languages**, and some contributing datasets
  had only one or two raters.

## Sources and licensing

Compiled from published divergent thinking datasets, including Patterson et al. (2023, multilingual
AUT), Dumas et al. (2020), Hass (2017), Hass et al. (2018), Beaty et al. (2018), Yang et al. (2023),
DiStefano et al. (2024), Acar et al. (2024), and others. See the paper's Appendix A for the full
list. Each source keeps its own terms; cite the original studies when you use their data.

**This repository is private while the paper is in preparation.**

## Citation

Organisciak, P., et al. (in prep). *Ocsai 2: Cross-lingual automated scoring of divergent thinking.*
