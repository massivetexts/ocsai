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

## Speed options (2026-12-17)

Ocsai 2 rows are short (about 85 tokens; p99 155), so a training step is bound by per-kernel
overhead, not FLOPs, and the old readout ran 41 full forward passes per row. All options are
opt-in; the defaults reproduce earlier runs, and `train_info.json` records what ran.

| option | what it does | changes the recipe? |
|---|---|---|
| `attn_implementation="sdpa"` | PyTorch fused attention instead of eager | no (numerics only) |
| `gradient_checkpointing=False` | no recomputed forward in the backward pass | no; needs memory (Gemma 4 12B at 16 rows does not fit an H100 without it) |
| `eval_batch_size=32` | val-loss batch, val rows sorted by length | no (every row has 3 target tokens) |
| batch 16 x accum 1 | instead of Ocsai 2's 8 x 2 | no: same rows per step, loss normalised over the step |
| `group_by_length=True` | length-bucketed training batches | **yes** (batch composition); off by default |
| `score_examples(readout="factored")` | log P(I.T) = log P(I) + log P(.\|I) + log P(T\|I.): 5 sequences per row, batched, right-padded; halves its batch on OOM | no: same probabilities (tested to 1e-4 on tiny Gemma 3, Gemma 4, Qwen 3.5) |

Measured on Modal, H100, LoRA r64, stand-in rows (`creativity-companion` branch
`prime-track1-sft`, `ocsai-prime/launch/speed_bench_modal.py`):

| | Qwen 3.5 9B | Gemma 4 12B |
|---|---|---|
| old: 8 x 2, eager, checkpointing (s/step) | 0.681 | ~1.0-1.25 (round 2) |
| old: 16 x 1, eager, checkpointing | 0.567 | 0.9-1.1 (round 2 smoke) |
| new: 16 x 1, sdpa, no checkpointing | 0.411 (peak 48 GB) | out of memory |
| new: 16 x 1, sdpa, checkpointing | | 1.08 on the longest rows (peak 30 GB) |
| new + `group_by_length` (recipe change) | 0.264 (peak 66 GB) | |
| val loss, s per 1,000 rows (batch 16 -> 32 sorted) | 14.9 -> 12.4 | -> 10.1 |
| readout, s per row (per-candidate -> factored) | 0.38-0.40 -> 0.052-0.056 | 0.52 (round 2) -> see the paper run |

flash-linear-attention 0.6.1 (Qwen 3.5's gated-delta-rule kernels) made no measurable
difference to the training step here (0.42 vs 0.41 s, identical losses); it is in the paper
image anyway. In the paper smokes, val loss on the lg val set ran at 5.2 (Qwen 9B) and 8.8
(Gemma 4 12B) s per 1,000 rows.

Readout parity on a real model: Qwen 3.5 9B round 2 adapter, 849 stand-in rows, factored
readout against the saved per-candidate predictions: mean within-task r .6982 (sdpa) / .7006 (eager) vs .7028,
41-candidate weighted mean r .9999 (max |diff| .054); weighted@5 max |diff| .35 where bf16
noise swaps a candidate in or out of the top five.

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
| same, `--with transformers==4.57.6 --with peft==0.17.1` | 4.57.6 | 0.17.1 | 12 | 1 |
| `uv run` without the extra (no torch) | none | none | 5 | 3 (the torch modules) |

The paper launcher has its own offline tests: `reviews/ocsai2/scripts/tests`, on branch
`open-ladder`. They passed 5 of 5 on both transformers lines.

## Switching Ocsai Prime over (done 2026-12-17, creativity-companion `prime-track1-sft`)

Prime (`creativity-companion`, `ocsai-prime/`) still runs its own copy. Switch it only once
its current Modal runs have finished. A relaunch-to-resume after the switch would continue a
checkpoint on different code.

1. **Merge this branch into ocsai-py's main first.** Prime's `prep/pyproject.toml` already
   has `ocsai = { path = "../../../ocs/ocsai-py", editable = true }`, and that path resolves
   to the main checkout `~/workprojects/ocs/ocsai-py`.
2. **Dependencies:** in Prime's `train` extra, replace the torch, transformers and accelerate
   pins with `"ocsai[train]"`. Prime pins `transformers<5` and lists no peft, while
   `ocsai[train]` allows `<6` and brings peft. Then run `uv sync --extra train` in
   `ocsai-prime/prep`.
3. **`ocsai_prime_prep/train.py`** becomes a re-export shim. Use explicit names, because
   `import *` skips the private ones Prime's tests use (`_best_tracker`, `_digit_ids`):
   `from ocsai.train.open_sft import (train, encode, target_loss, target_text, load_model,
   pick_device, last_complete_checkpoint, read_jsonl, TARGET_TOKENS, CHECKPOINT_FILES,
   WEIGHT_FILES, DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_LORA_EXCLUDE, LOSSES, _best_tracker,
   _digit_ids, _softcap, _weights_complete)`.
   Before deleting the old code, diff Prime's `train.py` against the ported commit
   (`6a508d3`) and port any later change here.
4. **`ocsai_prime_prep/evaluate.py`:** `CANDIDATES` and `score_examples` become imports from
   `ocsai.train.open_sft`. `metrics_table`, `calibration` and `write_report` stay in Prime.
   `score_examples` now adds a `top5_mass` column, so `predictions.csv` gains a column.
5. **`ocsai_prime_prep/ladder.py`:** `pending`, `job_mismatch`, `IDENTITY_KEYS` and
   `HEARTBEAT_STALE_S` become imports, with the same signatures (`job_mismatch` takes an
   optional `keys`). The rungs, `parse_method`, `make_jobs`, the memory check and the cost
   estimate stay in Prime.
6. **`launch/ladder_modal.py`:**
   - Both images mount only `ocsai_prime_prep`. Add the four trainer files, `ocsai/__init__.py`,
     `ocsai/train/{__init__,splits,open_sft}.py`, as the paper launcher does.
   - The two `CommitVolume` classes become `open_sft.commit_callback(runs.commit, beat)` (ladder)
     and `open_sft.commit_callback(runs.commit)` (`fulldata`).
   - The `fulldata` image pins transformers 4.57.6, which `ocsai[train]` allows.
7. **Tests:** Prime's `test_train_loss.py`, `test_train_resume.py` and `test_train_v5.py`
   are now in `tests/train/` here. Delete them in Prime, or keep them running against the
   shim. `test_ladder_plan.py` and `test_prep.py` stay.
