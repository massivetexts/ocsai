# Training open-weight Ocsai models

`ocsai.train.open_sft` fine-tunes an open-weight chat model (Gemma 3 or 4, Qwen 3.5, and so on)
to write Ocsai 2's score as "x.y" text (score token `43` becomes `4.3`), with the loss on the
target tokens only. It then reads the score back out over the 41 candidates 1.0 to 5.0. The
Ocsai 2 paper's launcher and Ocsai Prime both use it. It is data-agnostic: any chat JSONL whose
last message is the assistant's score token, as in `data/training/ocsai2/*.jsonl`.

## Install

```bash
pip install "ocsai[train] @ git+https://www.github.com/massivetexts/ocsai.git"
# or, in this checkout
uv sync --extra train
```

The `train` extra adds torch, transformers (`>=4.57,<6`), peft, accelerate and sentencepiece.
A plain `pip install ocsai` leaves them out, and `import ocsai.train.open_sft` still works
without them, because the heavy imports happen inside functions. Gemma 4 and Qwen 3.5 need
transformers 5.

## Use

```python
from pathlib import Path
from ocsai.train.open_sft import train, score_examples

res = train(Path("train.jsonl"), Path("val.jsonl"), Path("runs/e2b"),
            model_id="google/gemma-4-E2B-it", epochs=2, learning_rate=1e-5,
            batch_size=8, grad_accum=2, eval_steps=500, score_best=True,
            freeze=r"per_layer|vision|audio",            # full fine-tune, tables frozen
            # lora_r=64, lora_alpha=128, use_rslora=False, # or LoRA
            chat_template_kwargs={"enable_thinking": False},
            save_steps=1000, resume=True)                # restart-safe
pred = score_examples(res["model"], res["tokenizer"], res["device"], messages_list,
                      chat_template_kwargs={"enable_thinking": False})
# pred: weighted, weighted5 (Ocsai 2's weighted@5), top, confidence, top5_mass, candidate_mass
```

What `train()` does:

- `resume=True` continues from the newest *complete* checkpoint in `out_dir/checkpoints/`
  (`last_complete_checkpoint`; full, sharded and LoRA-adapter checkpoints all count, and a
  half-written one is skipped).
- `score_best=True` returns the lowest-val-loss weights, as Ocsai 2's `load_best_model_at_end` did.
- Everything it used goes into `out_dir/train_info.json`, including the chat-template kwargs
  and the prompt tail they produce. Give the readout the same kwargs, or it scores a different
  prompt.

For a remote run on a network volume, there are three helpers:

- `commit_callback(volume.commit, heartbeat)` commits after every checkpoint and eval.
- `pending(jobs, done, heartbeats)` is the relaunch rule: skip finished jobs and running ones.
- `job_mismatch(saved, new)` refuses to resume another job's checkpoint.

`OCSAI_TRAIN_DEVICE=cpu` forces the device; otherwise it's CUDA, then MPS, then CPU.

## The paper's runs (Appendix B)

`reviews/ocsai2/scripts/train_open_ladder_modal.py`, in the paper repo on branch
`open-ladder`, trains on `cluster_split_train_lg.jsonl` with the Ocsai 2 recipe and selects on
val. It scores the 14,486-row Study 2 test set and writes
`data/results/ocsai2_lg_<model>_eval_weighted5.csv` plus `.metadata.json`, in the format the
existing rows use. Then `dual_target_eval.py` and `finalize_ocsai2_metadata.py` run unchanged.
Its docstring has the commands. **Launching spends money on Modal and needs Peter's OK.**

The old scripts (`train_gemma3_270m_modal.py`, `train_open_single_token_modal.py`) are kept
unchanged, because the paper's existing open-model rows came from them.

## Tests

`tests/train/` runs offline on tiny random models, in seconds, on CPU. It needs the Gemma 3
tokenizer (and, for the transformers 5 tests, the Gemma 4 and Qwen 3.5 configs and tokenizers)
in the local Hugging Face cache, and skips what is missing.

```bash
# uv.lock resolves transformers 5.27.1 / peft 0.22.0 (Python 3.13): every test runs
HF_HUB_OFFLINE=1 uv run --extra train --with pytest pytest tests/train
# the transformers 4.57 line (the 270M reproduction's); the v5-only module skips
HF_HUB_OFFLINE=1 uv run --extra train --with transformers==4.57.6 --with peft==0.17.1 \
    --with pytest pytest tests/train
```

Last run, 2026-12-15, torch 2.15.0:

| env | transformers | peft | passed | skipped |
|---|---|---|---|---|
| venv, Python 3.12 | 4.57.6 | 0.17.1 | 12 | 1 (the v5-only module) |
| venv, Python 3.12 | 5.27.1 | 0.22.0 | 20 | 0 |
| `uv run --extra train`, Python 3.13 (uv.lock) | 5.27.1 | 0.22.0 | 20 | 0 |
