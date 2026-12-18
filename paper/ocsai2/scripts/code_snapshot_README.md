# Ocsai 2: archived code

This folder holds a frozen copy of the code behind the Ocsai 2 paper (Organisciak et al., in prep), kept
here so the project's data and the code that produced it sit together.

**The live, maintained code is on GitHub: https://github.com/massivetexts/ocsai.** Fixes and updates go
there, not here.

`{zip}` is `git archive` of GitHub tag `{tag}` (commit `{commit}`):
https://github.com/massivetexts/ocsai/tree/{tag}

## Where things are in the zip

- `ocsai/`: the `ocsai` Python library (prompters, scorers, LLM interfaces) and the open-weight trainer
  used in Appendix B (`ocsai/train/open_sft.py`).
- `notebooks/ocsai2-dataprep/`: data preparation (cleaning, combining, translation, cross-lingual
  clustering) and `trainOcsai2.ipynb`, which builds the clusters, targets, splits and fine-tuning files.
- `scripts/`: fine-tuning, evaluation, log-probability scoring, the unseen-task evaluation (Study 3,
  `scripts/unseen_eval/`), and `publish_ocsai2_data.py`, which packages the data in this project.
- `paper/ocsai2/`: the paper's figure, table and robustness scripts, the open-weight training and
  evaluation launchers, the encoder baselines in Appendix B (`paper/ocsai2/encoder_baselines/`), and the
  2026-12-18 correction for the duplicated Silvia et al. (2008) ratings.

The data is not in the zip; it is in this project's `data/` and `finetune/` folders. Some scripts contain
absolute paths from the authors' machines and expect the data under `data/` in the repository.
