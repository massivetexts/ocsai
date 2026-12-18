"""Fine-tune an open-weight model to write Ocsai 2's x.y score, and read the score back out.

This is the shared open-weight trainer: the Ocsai 2 paper's launcher
(`reviews/ocsai2/scripts/train_open_ladder_modal.py`) and Ocsai Prime both import it. It is
data-agnostic: it reads chat JSONL rows whose last message is the assistant's score token
("10" to "50") and knows nothing about any one dataset, prompt schema or launcher.

Install with the `train` extra (`pip install "ocsai[train]"`); a plain `pip install ocsai`
does not pull in torch or transformers, and importing this module without them works (every
torch / transformers / peft import is inside a function). Tested on transformers 4.57 and
5.x (Gemma 4 and Qwen 3.5 need 5.x).

Ported from Ocsai Prime (`creativity-companion`, `ocsai-prime/prep/ocsai_prime_prep/train.py`
and `evaluate.score_examples`, commit 6a508d3, 2026-12-15), which adapted
`reviews/ocsai2/scripts/train_gemma3_270m_modal.py` (the open Ocsai 2 Gemma 3 270M setup):
same "4.3"-style target text (score token / 10), loss on the target only. Runs on CUDA, Apple
MPS or CPU (`OCSAI_TRAIN_DEVICE` overrides the choice). fp16 is off on MPS. Never calls a paid
service, and never imports Modal.

What is here:

- `train()`: full fine-tune or LoRA (rank, alpha, rsLoRA, vision / audio towers excluded),
  `freeze` patterns, bf16 weights, `chat_template_kwargs`, val-loss checkpoint selection, and
  restart-safe checkpoints (`save_steps` + `resume`).
- `target_loss`: the loss on the target tokens only, with the final-logit soft-cap read from
  the text config (Gemma 4 keeps it under `text_config`).
- `last_complete_checkpoint`: the newest resumable checkpoint (full, sharded or LoRA adapter).
- `score_examples`: the 41-candidate readout (1.0 to 5.0) by teacher forcing, per candidate
  or factored (five sequences per prompt, batched; the same numbers, several times faster).
- Helpers for a restart-safe remote launcher: `commit_callback` (commit a volume after every
  checkpoint and eval, heartbeat), `pending` (the relaunch rule) and `job_mismatch` (refuse to
  resume another job's checkpoint).

Checkpoints are kept lean: no per-step Trainer checkpoints unless `save_steps` asks for them
(then only the latest). Weights are written at the end: `model/` (final) and `model-best/`
(lowest val loss), and `model-best/` only when the best step isn't the last one.

The loss is computed on the target tokens only (`ScoreTrainer`): the decoder's hidden states go
through the LM head at the few labelled positions, instead of building logits for every
position x 262k vocabulary. The cross-entropy is the same as the stock forward's, at a fraction
of the memory.

`loss="ce"` is that cross-entropy, the Ocsai 2 recipe. `loss="ce+se"` adds a regression-aware
term, after RAFT / TRACT (*unverified* papers): the squared error between the gold score and
the model's expected score. The target "4.3" is three tokens (integer, ".", tenth), so the
expectation is factorised and needs no extra forward pass: E[integer] over the digits 1-5 at
the first target position, plus E[tenth] / 10 over the digits 0-9 at the third, which is
conditioned on the gold integer (teacher forcing). The full 41-candidate expectation used at
inference is sum_I P(I) (I + E[tenth | I] / 10), so the training term is an approximation of
it in the tenth.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

DEFAULT_MODEL = "google/gemma-3-270m-it"
FALLBACK_MODEL = "unsloth/gemma-3-270m-it"  # ungated mirror, same weights


def target_text(token: str) -> str:
    return f"{int(token) / 10:.1f}"


def pick_device() -> str:
    """CUDA, else MPS, else CPU. `OCSAI_TRAIN_DEVICE` (e.g. "cpu") overrides the choice."""
    forced = os.environ.get("OCSAI_TRAIN_DEVICE")
    if forced:
        return forced
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


ATTN_IMPLEMENTATIONS = ("eager", "sdpa")


def load_model(model_id: str, dtype=None, attn_implementation: str = "eager"):
    """`dtype` None keeps fp32 (the local default); the LoRA runs on CUDA load bf16.
    `attn_implementation` "eager" is what every run before 2026-12-17 used; "sdpa" is
    PyTorch's fused attention (same math, less memory traffic)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if attn_implementation not in ATTN_IMPLEMENTATIONS:
        raise ValueError(f"attn_implementation must be one of {ATTN_IMPLEMENTATIONS}")
    last_err = None
    for mid in (model_id, FALLBACK_MODEL) if model_id == DEFAULT_MODEL else (model_id,):
        try:
            tok = AutoTokenizer.from_pretrained(mid)
            model = AutoModelForCausalLM.from_pretrained(mid, attn_implementation=attn_implementation,
                                                         **({"dtype": dtype} if dtype else {}))
            return tok, model, mid
        except Exception as e:  # gated repo, no network, ...
            last_err = e
            print(f"  could not load {mid}: {type(e).__name__}: {str(e)[:160]}")
    raise RuntimeError(f"No base model could be loaded: {last_err}")


# "4.3" -> "4", ".", "3" (checked in train()); also Gemma 4, Qwen 3.5, Ministral 3,
# Phi-4-mini, Granite 4.2 and OLMo 2 tokenizers in context (2026-12-15)
TARGET_TOKENS = 3
# No LoRA adapters on these: vision / audio towers and their projectors in multimodal checkpoints.
DEFAULT_LORA_EXCLUDE = r".*(vision|audio|visual|multi_modal_projector|embed_vision|embed_audio).*"


def _warmup_kwarg(ratio: float) -> dict:
    """transformers 5 dropped `warmup_ratio`; `warmup_steps` takes a float in [0, 1) as a ratio."""
    import inspect

    from transformers import TrainingArguments
    if "warmup_ratio" in inspect.signature(TrainingArguments.__init__).parameters:
        return {"warmup_ratio": ratio}
    return {"warmup_steps": ratio}


def _length_grouping_kwarg(on: bool) -> dict:
    """Length-bucketed training batches: `group_by_length` on transformers 4.x,
    `train_sampling_strategy="group_by_length"` on 5.x (which dropped the flag)."""
    import inspect

    from transformers import TrainingArguments
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "train_sampling_strategy" in params:
        return {"train_sampling_strategy": "group_by_length" if on else "random"}
    return {"group_by_length": on}


LOSSES = ("ce", "ce+se")


def encode(tok, messages: list[dict], max_length: int, chat_template_kwargs: dict | None = None) -> dict:
    """`chat_template_kwargs` go to `apply_chat_template` (e.g. `{"enable_thinking": False}`).
    Pass the same ones to `evaluate.score_examples`, or training and readout see different
    prompts: Qwen 3.5 4B/9B open a `<think>` block by default, 0.8B/2B close it, and Gemma 4
    12B appends an empty thought channel that E2B/E4B don't (checked 2026-12-15)."""
    prompt_text = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True,
                                          **(chat_template_kwargs or {}))
    full_text = prompt_text + target_text(messages[-1]["content"])
    prompt_ids = tok(prompt_text, add_special_tokens=False, truncation=True,
                     max_length=max_length)["input_ids"]
    enc = tok(full_text, add_special_tokens=False, truncation=True, max_length=max_length)
    n = min(len(prompt_ids), len(enc["input_ids"]))
    labels = [-100] * n + enc["input_ids"][n:]
    return {"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"], "labels": labels}


def _best_tracker(save_dir: Path | None = None):
    """A TrainerCallback that tracks the lowest eval loss and keeps those weights.

    With `save_dir`, the weights are written there (safetensors) whenever the loss
    improves, and nothing is held in memory: on a 16 GB Mac a CPU copy (about 1 GB
    for Gemma 3 270M) was enough to push training into swap. Without it, a CPU copy
    is kept in `state_dict`.
    """
    from transformers import TrainerCallback

    class BestWeights(TrainerCallback):
        def __init__(self):
            self.loss = None
            self.step = None
            self.epoch = None
            self.state_dict = None
            self.save_dir = save_dir

        def on_evaluate(self, args, state, control, metrics=None, model=None, **kw):
            loss = (metrics or {}).get("eval_loss")
            if loss is None or model is None or (self.loss is not None and loss >= self.loss):
                return
            self.loss, self.step, self.epoch = float(loss), state.global_step, state.epoch
            if self.save_dir is not None:
                model.save_pretrained(str(self.save_dir))  # ties are handled by save_pretrained
                (Path(self.save_dir) / "best.json").write_text(json.dumps(
                    {"eval_loss": self.loss, "step": self.step, "epoch": self.epoch}))
                return
            # Copy each storage once so tied weights (Gemma's embedding / lm_head) stay
            # shared and are written once, not twice.
            copies: dict = {}
            self.state_dict = {}
            for k, v in model.state_dict().items():
                key = (v.untyped_storage().data_ptr(), v.storage_offset(), tuple(v.shape))
                if key not in copies:
                    copies[key] = v.detach().to("cpu", copy=True)
                self.state_dict[k] = copies[key]

    return BestWeights()


def _digit_ids(tok) -> list[int]:
    ids = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    probe = tok("4.3", add_special_tokens=False)["input_ids"]
    if len(probe) != TARGET_TOKENS or probe[0] != ids[4] or probe[2] != ids[3]:
        raise RuntimeError(f"Tokenizer splits '4.3' as {probe}; the score loss assumes "
                           "single-digit tokens around '.'")
    return ids


def _softcap(model) -> float | None:
    """Final-logit soft-capping, read from the text config: multimodal configs (Gemma 4,
    Gemma 3 4B+) keep it under `text_config`, where `model.config` alone misses it (Gemma 4:
    30.0). Training without it while the readout's forward applies it would train and score
    different logits."""
    cfg = model.config
    cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
    return getattr(cfg, "final_logit_softcapping", None) or getattr(model.config, "final_logit_softcapping", None)


def target_loss(model, inputs: dict, loss: str = "ce", se_weight: float = 1.0,
                digit_ids: list[int] | None = None, num_items: int | None = None):
    """Loss on the labelled positions only. Returns (loss, parts) with parts for logging."""
    import torch
    import torch.nn.functional as F

    labels = inputs["labels"]
    hidden = model.get_decoder()(input_ids=inputs["input_ids"],
                                 attention_mask=inputs.get("attention_mask")).last_hidden_state
    mask = labels[:, 1:] != -100                       # position p predicts token p+1
    h = hidden[:, :-1][mask]                            # [N, H], row-major: row by row
    tgt = labels[:, 1:][mask]
    logits = model.get_output_embeddings()(h).float()   # [N, V]
    cap = _softcap(model)
    if cap:
        logits = torch.tanh(logits / cap) * cap
    ce_sum = F.cross_entropy(logits, tgt, reduction="sum")
    ce = ce_sum / (num_items if num_items else tgt.numel())
    parts = {"ce": float(ce_sum / tgt.numel())}
    if loss == "ce":
        return ce, parts
    if loss != "ce+se":
        raise ValueError(f"Unknown loss {loss!r}; choose from {LOSSES}")
    counts = mask.sum(1)
    if not bool((counts == TARGET_TOKENS).all()):
        raise RuntimeError(f"ce+se needs {TARGET_TOKENS} target tokens per row; got {counts.tolist()}")
    d = torch.tensor(digit_ids, device=logits.device)
    lg = logits.view(-1, TARGET_TOKENS, logits.shape[-1])
    tg = tgt.view(-1, TARGET_TOKENS)
    vals = torch.arange(10, device=logits.device, dtype=torch.float32)
    p_int = torch.softmax(lg[:, 0, d[1:6]], -1)         # digits 1-5
    p_dec = torch.softmax(lg[:, 2, d], -1)              # digits 0-9
    expected = (p_int * vals[1:6]).sum(-1) + (p_dec * vals).sum(-1) / 10
    lookup = torch.full((int(d.max()) + 1,), -1.0, device=logits.device)
    lookup[d] = vals
    gold = lookup[tg[:, 0]] + lookup[tg[:, 2]] / 10
    se = (expected - gold) ** 2
    parts["se"] = float(se.mean())
    # Normalise like the CE: under gradient accumulation the Trainer sums the micro-batch
    # losses without dividing (Gemma's forward takes **kwargs, so it passes
    # num_items_in_batch), so a per-micro-batch mean would weight SE grad_accum times.
    se_term = se.sum() / (num_items / TARGET_TOKENS) if num_items else se.mean()
    return ce + se_weight * se_term, parts


def _score_trainer(loss: str, se_weight: float, digit_ids: list[int]):
    from transformers import Trainer

    class ScoreTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            n = int(num_items_in_batch) if num_items_in_batch is not None and model.training else None
            value, parts = target_loss(model, inputs, loss, se_weight, digit_ids, n)
            if model.training and self.state.global_step % max(self.args.logging_steps, 1) == 0:
                self._parts = parts
            return (value, {"loss": value}) if return_outputs else value

        def log(self, logs, *args, **kw):
            if "loss" in logs and getattr(self, "_parts", None):
                logs = {**logs, **{f"train_{k}": round(v, 4) for k, v in self._parts.items()}}
            return super().log(logs, *args, **kw)

    return ScoreTrainer


CHECKPOINT_FILES = ("trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth",
                    "model.safetensors")
# The weights file(s) differ by method: `model.safetensors` (one shard), an index plus every
# shard it names (a full fine-tune above ~5 GB), or `adapter_model.safetensors` (LoRA: the
# Trainer saves only the adapter). Any one complete form counts.
WEIGHT_FILES = ("model.safetensors", "adapter_model.safetensors")
WEIGHT_INDEX = "model.safetensors.index.json"


def _weights_complete(p: Path) -> bool:
    if any((p / f).exists() for f in WEIGHT_FILES):
        return True
    idx = p / WEIGHT_INDEX
    if not idx.exists():
        return False
    try:
        shards = set(json.loads(idx.read_text())["weight_map"].values())
    except (ValueError, KeyError):
        return False  # index itself half-written
    return bool(shards) and all((p / f).exists() for f in shards)


def last_complete_checkpoint(root: Path) -> str | None:
    """The highest-step `checkpoint-N` under `root` that holds every file a resume needs.
    A container stopped mid-save can leave a newer, partial checkpoint (seen on Modal:
    no trainer_state.json); that one is skipped, not resumed from. Weights count in any
    of their three forms (`_weights_complete`)."""
    if not root.is_dir():
        return None
    ckpts = sorted((p for p in root.glob("checkpoint-*") if p.name.split("-")[-1].isdigit()),
                   key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for p in ckpts:
        if all((p / f).exists() for f in CHECKPOINT_FILES[:-1]) and _weights_complete(p):
            return str(p)
        print(f"  [train] skipping incomplete checkpoint {p.name}", flush=True)
    return None


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def train(train_file: Path, val_file: Path | None, out_dir: Path, model_id: str = DEFAULT_MODEL,
          epochs: float = 3.0, learning_rate: float = 2e-5, batch_size: int = 2,
          grad_accum: int = 4, max_steps: int = -1, max_length: int = 384, seed: int = 42,
          save_model: bool = True, loss: str = "ce", se_weight: float = 1.0,
          max_train: int | None = None, lora_r: int = 0, eval_steps: int | None = None,
          precision: str = "auto", score_best: bool = False, save_steps: int | None = None,
          resume: bool = False, callbacks: list | None = None, lora_alpha: int | None = None,
          use_rslora: bool = False, lora_exclude: str | None = DEFAULT_LORA_EXCLUDE,
          freeze: str | None = None, chat_template_kwargs: dict | None = None,
          dtype: str = "auto", attn_implementation: str = "eager",
          gradient_checkpointing: bool = True, eval_batch_size: int | None = None,
          group_by_length: bool = False) -> dict:
    """`max_train` keeps the first N training rows after a seeded shuffle (same rows for
    every loss, so variants compare on the same data). `lora_r` > 0 trains LoRA adapters
    (rank r, all linear layers; needs `peft`) instead of every weight: for the bigger
    models (Gemma 4, Qwen 3.5). On CUDA the run is bf16 where the GPU supports it (Gemma 3
    overflows in fp16), else fp16.

    `eval_steps` evaluates on the val file every that many optimizer steps instead of once
    per epoch (Ocsai 2's script: every 500). `precision` "fp16" forces fp16 mixed precision
    on CUDA (Ocsai 2 ran fp16 AMP on a T4, where torch reports emulated bf16 as supported);
    "auto" keeps the bf16-where-supported rule. `score_best` returns the lowest-val-loss
    weights (reloaded from `model-best/`) instead of the final ones, as Ocsai 2's
    `load_best_model_at_end` did; it needs `save_model`.

    `save_steps` writes a resumable checkpoint (weights, optimizer, scheduler, RNG state)
    to `out_dir/checkpoints/` every that many steps, keeping only the latest. With
    `resume`, training continues from the latest checkpoint there, if any, and the best
    tracker starts from `model-best/best.json`: the lowest val loss seen by any earlier
    attempt, whose weights are the ones on disk. `callbacks` are extra TrainerCallbacks
    (a Modal launcher commits its volume from one: `commit_callback`).

    LoRA: `lora_alpha` defaults to 2 x `lora_r` (the old fixed rule, and ocsai-py's r16/a32 and
    r64/a128 OLMo runs). `use_rslora` scales by alpha / sqrt(r) instead of alpha / r, which
    keeps high ranks from being under-scaled. `lora_exclude` is a regex of module names that
    get no adapter: the vision and audio towers of multimodal checkpoints (Gemma 4, Qwen 3.5
    and Gemma 3 4B+ load with them), which text-only training never uses.
    `freeze` is a regex of parameter names to freeze in a full fine-tune (for example Gemma
    4's per-layer embedding tables, about 2.4B of E2B's 5.1B). Frozen parameters get no
    optimizer state, which is what makes a full fine-tune of E2B fit on one 80 GB GPU.
    `dtype` "bf16" loads the base weights in bf16 for a full fine-tune too (halves weight
    memory; the optimizer state then is bf16 as well, a different recipe from the 270M run's
    fp32 master weights), "auto" keeps fp32 for full fine-tuning and bf16 for LoRA on CUDA.
    `chat_template_kwargs` go to the chat template in training and are recorded with the
    prompt tail they produce; the readout must get the same ones.

    Speed options (added 2026-12-17; the defaults keep the earlier behaviour, and
    train_info.json records them). Ocsai 2 rows are short (about 85 tokens), so a step is
    bound by per-kernel overhead, not by FLOPs:

    - `attn_implementation` "sdpa" instead of "eager".
    - `gradient_checkpointing=False` skips recomputing every layer's forward in the backward
      pass. Same gradients; more activation memory, which short rows on an 80 GB GPU can afford.
    - `eval_batch_size` sets the val-loss batch (default: `batch_size`) and sorts the val rows
      by length, so batches carry little padding. The val loss is a mean over rows that all have
      the same three target tokens, so the order does not change it.
    - `group_by_length` buckets training batches by length (transformers' LengthGroupedSampler).
      It changes which rows share a batch, so it is a recipe change, unlike the three above.

    Batch 16 x accumulation 1 gives the same gradient as Ocsai 2's 8 x 2: the Trainer
    normalises the summed loss by the target tokens of the whole optimizer step."""
    import random

    import torch
    from transformers import DataCollatorForSeq2Seq, TrainingArguments, set_seed

    set_seed(seed)
    device = pick_device()
    if precision not in ("auto", "fp16"):
        raise ValueError(f"precision must be 'auto' or 'fp16', not {precision!r}")
    cuda_bf16 = device == "cuda" and precision == "auto" and torch.cuda.is_bf16_supported()
    if dtype not in ("auto", "bf16"):
        raise ValueError(f"dtype must be 'auto' or 'bf16', not {dtype!r}")
    want_bf16 = cuda_bf16 and (lora_r or dtype == "bf16")
    tok, model, used_model = load_model(model_id, torch.bfloat16 if want_bf16 else None,
                                        attn_implementation)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    if loss not in LOSSES:
        raise ValueError(f"Unknown loss {loss!r}; choose from {LOSSES}")
    digit_ids = _digit_ids(tok)
    if lora_r:
        from peft import LoraConfig, get_peft_model
        model.enable_input_require_grads()  # gradient checkpointing with frozen embeddings
        lora_alpha = lora_alpha or 2 * lora_r
        model = get_peft_model(model, LoraConfig(
            r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05, use_rslora=use_rslora,
            target_modules="all-linear", exclude_modules=lora_exclude, task_type="CAUSAL_LM"))
        model.print_trainable_parameters()
    elif freeze:
        import re as _re
        pat = _re.compile(freeze)
        for name, prm in model.named_parameters():
            if pat.search(name):
                prm.requires_grad_(False)
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())

    def complete(rows):
        # A row whose prompt fills max_length loses some or all of its target tokens;
        # training on a partial target teaches the wrong thing, so it is dropped.
        return [r for r in rows if sum(x != -100 for x in r["labels"]) == TARGET_TOKENS]

    raw_train = read_jsonl(train_file)
    if max_train and len(raw_train) > max_train:
        random.Random(seed).shuffle(raw_train)
        raw_train = raw_train[:max_train]
    enc_train = [encode(tok, r["messages"], max_length, chat_template_kwargs) for r in raw_train]
    train_rows = complete(enc_train)
    val_rows, enc_val = [], []
    if val_file and val_file.exists():
        enc_val = [encode(tok, r["messages"], max_length, chat_template_kwargs) for r in read_jsonl(val_file)]
        val_rows = complete(enc_val)
        if eval_batch_size:
            val_rows.sort(key=lambda r: len(r["input_ids"]))  # less padding per eval batch
    lengths = [len(r["input_ids"]) for r in enc_train]
    truncation = {"train_rows_read": len(enc_train), "train_rows_dropped": len(enc_train) - len(train_rows),
                  "val_rows_dropped": len(enc_val) - len(val_rows), "max_length": max_length,
                  "train_tokens_max": max(lengths, default=0),
                  "train_tokens_mean": round(sum(lengths) / max(len(lengths), 1), 1)}
    if truncation["train_rows_dropped"] or truncation["val_rows_dropped"]:
        print(f"  [train] dropped rows whose target was truncated: {truncation}")
    if not train_rows:
        raise RuntimeError(f"No training rows in {train_file}")

    out_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size or batch_size,
        gradient_accumulation_steps=grad_accum,
        **_warmup_kwarg(0.03),
        logging_steps=5,
        save_strategy="steps" if save_steps else "no",
        save_steps=save_steps,
        save_total_limit=1 if save_steps else None,
        eval_strategy=("steps" if eval_steps else "epoch") if val_rows else "no",
        eval_steps=eval_steps,
        fp16=device == "cuda" and not cuda_bf16,
        gradient_checkpointing=gradient_checkpointing,
        **_length_grouping_kwarg(group_by_length),
        bf16=cuda_bf16,
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        prediction_loss_only=True,
    )
    collator = DataCollatorForSeq2Seq(tokenizer=tok, model=model, label_pad_token_id=-100,
                                      pad_to_multiple_of=8, return_tensors="pt")
    model_dir, best_dir = out_dir / "model", out_dir / "model-best"
    best = _best_tracker(best_dir if save_model else None)
    if not save_model:
        best.save_dir, best.state_dict = None, None  # track the loss only
    trainer = _score_trainer(loss, se_weight, digit_ids)(
        model=model, args=args, train_dataset=train_rows, eval_dataset=val_rows or None,
        data_collator=collator, callbacks=[best, *(callbacks or [])])
    resumed_from = None
    if resume:
        resumed_from = last_complete_checkpoint(out_dir / "checkpoints")
        prior = best_dir / "best.json"
        if resumed_from and save_model and prior.exists():
            b = json.loads(prior.read_text())
            best.loss, best.step, best.epoch = b["eval_loss"], b["step"], b["epoch"]
        print(f"  [train] resume: {resumed_from or 'no checkpoint, starting at step 0'}; "
              f"best so far {best.loss} at step {best.step}", flush=True)
    t0 = time.time()
    result = trainer.train(resume_from_checkpoint=resumed_from)
    elapsed = time.time() - t0
    eval_metrics = trainer.evaluate() if val_rows else {}
    best_is_final = best.step is None or best.step == result.global_step
    if save_model:
        trainer.save_model(str(model_dir))
        tok.save_pretrained(str(model_dir))
        if best_is_final:
            shutil.rmtree(best_dir, ignore_errors=True)  # same weights as model/
        else:
            tok.save_pretrained(str(best_dir))
    try:
        (out_dir / "checkpoints").rmdir()  # Trainer creates it; with save_strategy="no" it stays empty
    except OSError:
        pass
    log = [h for h in trainer.state.log_history if "loss" in h or "eval_loss" in h]
    final_model, scored_with = trainer.model, "final weights (model/)"
    if score_best and save_model and not best_is_final:
        if lora_r:
            # model-best/ holds only the adapter: load it into the trained model in place.
            from peft import load_peft_weights, set_peft_model_state_dict
            set_peft_model_state_dict(trainer.model, load_peft_weights(str(best_dir), device=device))
            final_model = trainer.model
        else:
            # Free the optimizer state and gradients first: for E2B they are ~18 GB, and the
            # best weights (~20 GB) load next to the trained model.
            import gc

            from transformers import AutoModelForCausalLM
            trainer.optimizer, trainer.lr_scheduler = None, None
            trainer.model.zero_grad(set_to_none=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            final_model = AutoModelForCausalLM.from_pretrained(
                str(best_dir), attn_implementation=attn_implementation,
                **({"dtype": torch.bfloat16} if want_bf16 else {}))
            final_model.to(device)
        scored_with = f"best val loss (model-best/, step {best.step})"
    info = {
        "base_model": used_model, "device": device, "torch": torch.__version__,
        "loss": loss, "se_weight": se_weight if loss == "ce+se" else None, "lora_r": lora_r,
        "lora_alpha": (lora_alpha if lora_r else None), "use_rslora": use_rslora if lora_r else None,
        "freeze": None if lora_r else freeze, "params_trainable": n_trainable, "params_total": n_total,
        "chat_template_kwargs": chat_template_kwargs,
        "prompt_tail": tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False,
                                               add_generation_prompt=True,
                                               **(chat_template_kwargs or {}))[-40:],
        "transformers": __import__("transformers").__version__,
        "precision": "bf16" if cuda_bf16 else ("fp16" if device == "cuda" else "fp32"),
        "weights_dtype": "bf16" if want_bf16 else "fp32",
        "max_train": max_train, "truncation": truncation, "seed": seed,
        "peak_mps_gb": (round(torch.mps.driver_allocated_memory() / 2**30, 2)
                        if device == "mps" else None),
        "train_file": str(train_file), "val_file": str(val_file) if val_file else None,
        "n_train": len(train_rows), "n_val": len(val_rows), "epochs": epochs,
        "max_steps": max_steps, "learning_rate": learning_rate, "batch_size": batch_size,
        "grad_accum": grad_accum, "global_steps": result.global_step,
        "train_loss": result.training_loss, "eval": eval_metrics,
        "seconds": round(elapsed, 1), "model_dir": str(model_dir) if save_model else None,
        "best_eval_loss": best.loss, "best_step": best.step, "best_epoch": best.epoch,
        "best_is_final": best_is_final,
        "best_model_dir": (str(model_dir if best_is_final else best_dir) if save_model else None),
        "scored_with": scored_with, "eval_steps": eval_steps, "precision_arg": precision,
        "save_steps": save_steps, "resumed_from": resumed_from,
        "attn_implementation": attn_implementation, "gradient_checkpointing": gradient_checkpointing,
        "eval_batch_size": eval_batch_size or batch_size, "group_by_length": group_by_length,
        "log_history": log,
    }
    (out_dir / "train_info.json").write_text(json.dumps(info, indent=1, default=str))
    return {"info": info, "model": final_model, "tokenizer": tok, "device": device}


# ------------------------------------------------------------------ readout (41 candidates)
CANDIDATES = [round(x / 10, 1) for x in range(10, 51)]


READOUTS = ("per_candidate", "factored")


def _summarise(lp) -> dict:
    """The readout columns from the 41 candidates' log-probabilities."""
    import numpy as np
    lp = np.asarray(lp, dtype=float)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    top5 = np.argsort(-p)[:5]
    c = np.array(CANDIDATES)
    return {
        "weighted": float((p * c).sum()),
        "weighted5": float((p[top5] * c[top5]).sum() / p[top5].sum()),
        "top": CANDIDATES[int(p.argmax())],
        "confidence": float(p.max()),
        "top5_mass": float(np.exp(lp[top5]).sum()),
        "candidate_mass": float(np.exp(lp).sum()),
    }


def score_examples(model, tok, device: str, messages_list: list[list[dict]],
                   batch_size: int = 41, chat_template_kwargs: dict | None = None,
                   readout: str = "per_candidate", batch_rows: int = 64):
    """Score each prompt over the 41 candidates "1.0" to "5.0" by teacher forcing. Returns a
    DataFrame with one row per prompt:

    - `weighted`: the probability-weighted mean over all 41 candidates;
    - `weighted5`: the mean over the five most likely, renormalised (Ocsai 2's weighted@5);
    - `top`: the most likely candidate (Ocsai 2's top-1 `prediction`);
    - `confidence`: the top candidate's probability, normalised over the 41;
    - `top5_mass`: the summed absolute probability of the top five candidates (what the Ocsai 2
      paper's evaluators write as `confidence`);
    - `candidate_mass`: the absolute probability of all 41 candidates.

    `messages_list` rows may end with the assistant's answer (it is dropped). Pass the
    `chat_template_kwargs` the model was trained with (`train()` records them in
    train_info.json), or the readout sees a different prompt. No truncation: prompts longer
    than training's `max_length` are scored whole.

    `readout` picks how, with the same result:

    - "per_candidate" (the default, and every run before 2026-12-17): one forward pass per
      candidate, 41 per prompt, one prompt at a time.
    - "factored": "I.T" is three tokens, so log P("I.T") = log P(I) + log P("." | I) +
      log P(T | I "."). Five sequences per prompt (the prompt plus "1." ... "5.") hold every
      one of those terms, and prompts are batched `batch_rows` at a time, sorted by length
      and right-padded. About 8x fewer tokens, and full batches. A prompt whose candidates do
      not tokenize as prompt + [digit, ".", digit] falls back to the per-candidate path."""
    import pandas as pd
    import torch

    if readout not in READOUTS:
        raise ValueError(f"readout must be one of {READOUTS}, not {readout!r}")
    model.eval()
    model.to(device)
    if device == "mps":
        torch.mps.empty_cache()
    prompts = []
    for msgs in messages_list:
        prompt_msgs = msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs
        prompts.append(tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True,
                                               **(chat_template_kwargs or {})))
    if readout == "factored":
        logps = _factored_logps(model, tok, device, prompts, batch_rows)
    else:
        logps = [None] * len(prompts)
    for i, lp in enumerate(logps):
        if lp is None:
            logps[i] = _per_candidate_logps(model, tok, device, prompts[i], batch_size)
    return pd.DataFrame([_summarise(lp) for lp in logps])


def _per_candidate_logps(model, tok, device: str, prompt: str, batch_size: int) -> list[float]:
    """The 41 candidates' log-probabilities, one forward pass per candidate."""
    import torch

    cand_text = [f"{c:.1f}" for c in CANDIDATES]
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    seqs, spans = [], []
    for ct in cand_text:
        ids = tok(prompt + ct, add_special_tokens=False)["input_ids"]
        # candidate tokens are everything after the shared prompt prefix
        k = len(p_ids)
        while k > 0 and ids[:k] != p_ids[:k]:
            k -= 1
        seqs.append(ids)
        spans.append((k, len(ids)))
    # Score candidates in groups of equal length: no padding, and only the logits for
    # the candidate positions are materialised (Gemma's vocab is 262k, so full-sequence
    # logits for 41 candidates would not fit in memory).
    logps = [0.0] * len(seqs)
    by_len: dict[int, list[int]] = {}
    for i, s in enumerate(seqs):
        by_len.setdefault(len(s), []).append(i)
    for L, idxs in by_len.items():
        for b in range(0, len(idxs), batch_size):
            chunk = idxs[b:b + batch_size]
            a = min(spans[i][0] for i in chunk)
            keep = L - a + 1
            inp = torch.tensor([seqs[i] for i in chunk], device=device)
            with torch.no_grad():
                logits = model(input_ids=inp, logits_to_keep=keep).logits.float()
            lp = torch.log_softmax(logits, -1)  # [B, keep, V]; row q is position (L - keep + q)
            for j, i in enumerate(chunk):
                s_ids, (ai, e) = seqs[i], spans[i]
                logps[i] = sum(lp[j, (t - 1) - (L - keep), s_ids[t]].item() for t in range(ai, e))
            del logits, lp
    return logps


def _factored_batch(decoder, head, cap, chunk, p_ids, digits, dot, pad, device) -> dict:
    """One right-padded batch of (prompt, I) sequences -> {(row, I): (log P(I), log P(. | I),
    [log P(T | I .) for T = 0-9])}."""
    import torch

    L = max(len(p_ids[i]) for i, _ in chunk) + 2
    inp = torch.full((len(chunk), L), pad, dtype=torch.long)
    att = torch.zeros((len(chunk), L), dtype=torch.long)
    pos = []
    for j, (i, I) in enumerate(chunk):
        ids = p_ids[i] + [digits[I], dot]
        inp[j, :len(ids)] = torch.tensor(ids)
        att[j, :len(ids)] = 1
        n = len(p_ids[i])
        pos.append([n - 1, n, n + 1])  # these predict I, ".", T
    with torch.no_grad():
        hidden = decoder(input_ids=inp.to(device), attention_mask=att.to(device)).last_hidden_state
        rows = torch.arange(len(chunk), device=device)[:, None]
        h = hidden[rows, torch.tensor(pos, device=device)]          # [B, 3, H]
        del hidden
        logits = head(h).float()
        if cap:
            logits = torch.tanh(logits / cap) * cap
        lp = torch.log_softmax(logits, -1)
        del logits
        dig = torch.tensor(digits, device=device)
        p_int = lp[:, 0, :].gather(1, dig[None, :].expand(len(chunk), -1)).cpu()
        p_dot = lp[:, 1, dot].cpu()
        p_dec = lp[:, 2, :].gather(1, dig[None, :].expand(len(chunk), -1)).cpu()
        del lp
    return {(i, I): (float(p_int[j, I]), float(p_dot[j]), p_dec[j].tolist())
            for j, (i, I) in enumerate(chunk)}


def _factored_logps(model, tok, device: str, prompts: list[str], batch_rows: int) -> list:
    """The 41 candidates' log-probabilities from five sequences per prompt (see
    `score_examples`), or None for a prompt that needs the per-candidate path."""
    import torch

    digits = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
    dot = tok(".", add_special_tokens=False)["input_ids"]
    if len(dot) != 1:
        return [None] * len(prompts)
    dot = dot[0]
    cand_text = [f"{c:.1f}" for c in CANDIDATES]
    expect = [[digits[int(ct[0])], dot, digits[int(ct[2])]] for ct in cand_text]
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    ok = []
    for i, prompt in enumerate(prompts):  # the tokenizer must append the candidate unchanged
        full = tok([prompt + ct for ct in cand_text], add_special_tokens=False)["input_ids"]
        n = len(p_ids[i])
        ok.append(all(f[:n] == p_ids[i] and f[n:] == e for f, e in zip(full, expect)))
    seqs = [(i, I) for i in range(len(prompts)) if ok[i] for I in range(1, 6)]
    seqs.sort(key=lambda x: len(p_ids[x[0]]))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    decoder, head, cap = model.get_decoder(), model.get_output_embeddings(), _softcap(model)
    terms: dict = {}  # (row, I) -> (log P(I), log P("." | I), log P(T | I ".") for T = 0-9)
    per_batch = 5 * max(1, batch_rows)
    b = 0
    while b < len(seqs):
        chunk = seqs[b:b + per_batch]
        try:
            got = _factored_batch(decoder, head, cap, chunk, p_ids, digits, dot, pad, device)
        except torch.OutOfMemoryError:
            if per_batch <= 5:
                raise
            per_batch = max(5, per_batch // 2)  # a big model next to its optimizer state
            if device == "cuda":
                torch.cuda.empty_cache()
            print(f"  [score] out of memory; {per_batch // 5} prompts per batch from here", flush=True)
            continue
        terms.update(got)
        b += len(chunk)
    out = []
    for i in range(len(prompts)):
        if not ok[i]:
            out.append(None)
            continue
        lps = []
        for ct in cand_text:
            I, T = int(ct[0]), int(ct[2])
            a, d, dec = terms[(i, I)]
            lps.append(a + d + dec[T])
        out.append(lps)
    return out


# ------------------------------------------------ restart-safe remote runs (no Modal import)
HEARTBEAT_STALE_S = 15 * 60  # `commit_callback` writes the heartbeat at least every 2 minutes

# The job fields that define what a checkpoint holds. A relaunch whose job differs in any of
# them must not resume the old checkpoint (for example a 400-row smoke under the same name).
# Fields like save_steps, eval_steps or the GPU may change between attempts.
IDENTITY_KEYS = ("model", "method", "lora_r", "lora_alpha", "use_rslora", "loss", "epochs",
                 "seed", "max_train", "batch", "accum", "lr", "freeze", "dtype",
                 "chat_template_kwargs", "group_by_length")
# Identity keys added later, with the value a job.json written before them implies. (The other
# speed options, attention kernel, gradient checkpointing and eval batch, give the same
# gradients, so they may change between attempts.)
IDENTITY_DEFAULTS = {"group_by_length": False}


def job_mismatch(saved: dict, new: dict, keys: tuple = IDENTITY_KEYS) -> list[str]:
    """Identity fields that differ between the job saved with a checkpoint and a relaunch.
    A key missing from either side counts as its `IDENTITY_DEFAULTS` value, if it has one."""
    d = IDENTITY_DEFAULTS
    return [k for k in keys if saved.get(k, d.get(k)) != new.get(k, d.get(k))]


def pending(jobs: list[dict], done: set[str], heartbeats: dict[str, float] | None = None,
            now: float | None = None) -> tuple[list[dict], list[str]]:
    """The relaunch rule, for jobs keyed by `name`. A job in `done` (its final summary is on
    the volume) is not spawned again. A job whose heartbeat is younger than HEARTBEAT_STALE_S
    is presumably still running (another relaunch, or a job this relaunch would otherwise
    duplicate into the same checkpoint folder) and is not spawned either. Every other job is
    spawned and resumes from its newest complete checkpoint, if any. Returns (to spawn, alive)."""
    now = time.time() if now is None else now
    hb = heartbeats or {}
    alive = [j["name"] for j in jobs if j["name"] not in done
             and now - hb.get(j["name"], -1e18) < HEARTBEAT_STALE_S]
    return [j for j in jobs if j["name"] not in done and j["name"] not in alive], alive


def write_heartbeat(path: Path) -> None:
    Path(path).write_text(json.dumps({"t": time.time()}))


def commit_callback(commit, heartbeat=None, every_s: float = 120.0):
    """A TrainerCallback for a run whose outputs sit on a network volume (Modal's): `commit()`
    after every checkpoint and every eval (which may have written `model-best/`), so a stopped
    container leaves them behind for a resume. With `heartbeat` (a callable, e.g.
    `lambda: write_heartbeat(root / "heartbeat.json")`), it is called before each of those
    commits and at least every `every_s` seconds of training, with a commit, so a relaunch
    can tell a running job (see `pending`) from a dead one. Takes callables, so this module
    never imports Modal: pass `volume.commit`."""
    from transformers import TrainerCallback

    class CommitVolume(TrainerCallback):
        last = 0.0

        def _sync(self):
            if heartbeat is not None:
                heartbeat()
            commit()

        def on_save(self, args, state, control, **kw):
            self._sync()
            print(f"volume committed after checkpoint at step {state.global_step}", flush=True)

        def on_evaluate(self, args, state, control, **kw):
            self._sync()

        def on_step_end(self, args, state, control, **kw):
            if heartbeat is not None and time.time() - self.last > every_s:
                self.last = time.time()
                self._sync()

    return CommitVolume()
