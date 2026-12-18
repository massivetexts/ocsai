"""Train OCSAI 2 on Gemma 3 270M using Modal.

**For new runs, use `train_open_ladder_modal.py` and `ocsai.train.open_sft` (ocsai-py)
instead** (2026-12-15): restart-safe (spawned calls, resumable checkpoints), transformers 5
(Gemma 4, Qwen 3.5), LoRA rank / alpha / rsLoRA, and the same paper output format. This script
is kept unchanged because the paper's existing open-model results came from it.

Usage (from this reviews/ocsai2 directory):

1) Authenticate Modal:
   modal token new

2) Create Hugging Face secret (after accepting Gemma license on HF):
   modal secret create huggingface-secret HF_TOKEN=hf_xxx

3) Run a smoke training pass on the small split:
   modal run scripts/train_gemma3_270m_modal.py \
     --train-file cluster_split_train_sm.jsonl \
     --val-file cluster_split_val_sm.jsonl \
     --run-name ocsai2-gemma3-270m-smoke

4) Run a full training pass:
   modal run scripts/train_gemma3_270m_modal.py \
     --train-file cluster_split_train_lg.jsonl \
     --val-file cluster_split_val_lg.jsonl \
     --run-name ocsai2-gemma3-270m-main
"""

from __future__ import annotations

import inspect
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ocsai2-gemma3-270m-train"
MODEL_ID = "google/gemma-3-270m-it"
DATA_VOLUME_NAME = "ocsai2-training-data"
ARTIFACT_VOLUME_NAME = "ocsai2-gemma3-artifacts"

DEFAULT_TRAIN_FILE = "cluster_split_train_sm.jsonl"
DEFAULT_VAL_FILE = "cluster_split_val_sm.jsonl"

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
artifact_volume = modal.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True)
hf_secret = modal.Secret.from_name("huggingface-secret", required_keys=["HF_TOKEN"])

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.3.0,<2.7.0",
        "transformers>=4.51.0,<4.58.0",
        "datasets>=3.4.0,<4.0.0",
        "peft>=0.15.0,<0.19.0",
        "accelerate>=1.5.0,<1.9.0",
        "sentencepiece>=0.2.0",
    )
)


def _guess_local_training_data_dir() -> Path:
    """Find ../../data/training/ocsai2 from nearby parent folders."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data" / "training" / "ocsai2"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Could not find data/training/ocsai2 automatically. "
        "Pass --local-data-dir explicitly."
    )


def _resolve_data_dir(local_data_dir: str | None) -> Path:
    if local_data_dir:
        path = Path(local_data_dir).expanduser().resolve()
    else:
        path = _guess_local_training_data_dir()
    if not path.exists():
        raise FileNotFoundError(f"Local data dir does not exist: {path}")
    return path


def _upload_split_files(local_data_dir: Path, train_file: str, val_file: str) -> None:
    local_train = local_data_dir / train_file
    local_val = local_data_dir / val_file

    if not local_train.exists():
        raise FileNotFoundError(f"Missing train file: {local_train}")
    if not local_val.exists():
        raise FileNotFoundError(f"Missing val file: {local_val}")

    with data_volume.batch_upload(force=True) as batch:
        batch.put_file(str(local_train), f"/{train_file}")
        batch.put_file(str(local_val), f"/{val_file}")


def _set_eval_strategy(training_kwargs: dict[str, Any]) -> None:
    """Support both transformers argument names."""
    from transformers import TrainingArguments

    params = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in params:
        training_kwargs["eval_strategy"] = "steps"
    else:
        training_kwargs["evaluation_strategy"] = "steps"


@app.function(
    image=image,
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
    secrets=[hf_secret],
)
def train_remote(
    train_file: str,
    val_file: str,
    run_name: str,
    model_id: str = MODEL_ID,
    use_lora: bool = False,
    learning_rate: float = 2e-5,
    num_train_epochs: float = 2.0,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    max_length: int = 384,
    save_steps: int = 500,
    eval_steps: int = 500,
    warmup_ratio: float = 0.03,
    seed: int = 42,
) -> dict[str, Any]:
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    set_seed(seed)

    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        raise RuntimeError("Missing HF_TOKEN in environment.")

    train_path = Path("/data") / train_file
    val_path = Path("/data") / val_file
    if not train_path.exists():
        raise FileNotFoundError(f"Train split not found in volume: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Val split not found in volume: {val_path}")

    timestamp = datetime.utcnow().strftime("%Y%m%d-%H%M%S")
    run_id = f"{run_name}-{timestamp}"
    output_dir = Path("/artifacts") / run_id
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # Gemma 3 270M is small enough to support full fine-tuning on a T4.
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        token=hf_token,
        device_map=None,
    )

    if use_lora:
        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora_config)

    def encode_example(example: dict[str, Any]) -> dict[str, Any]:
        messages = example["messages"]
        if not messages or messages[-1]["role"] != "assistant":
            raise ValueError("Expected last message to be assistant output.")

        prompt_messages = messages[:-1]
        target = messages[-1]["content"].strip()
        target_text = f"{int(target) / 10:.1f}"

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        full_text = prompt_text + target_text

        prompt_ids = tokenizer(
            prompt_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )["input_ids"]
        full_enc = tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
        )

        input_ids = full_enc["input_ids"]
        attention_mask = full_enc["attention_mask"]
        prompt_len = min(len(prompt_ids), len(input_ids))

        labels = [-100] * prompt_len + input_ids[prompt_len:]
        has_target = int(any(token_id != -100 for token_id in labels))
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "has_target": has_target,
        }

    train_raw = load_dataset("json", data_files=str(train_path), split="train")
    val_raw = load_dataset("json", data_files=str(val_path), split="train")

    train_ds = train_raw.map(encode_example, remove_columns=train_raw.column_names)
    val_ds = val_raw.map(encode_example, remove_columns=val_raw.column_names)

    train_ds = train_ds.filter(lambda row: row["has_target"] == 1)
    val_ds = val_ds.filter(lambda row: row["has_target"] == 1)

    train_ds = train_ds.remove_columns(["has_target"])
    val_ds = val_ds.remove_columns(["has_target"])

    training_kwargs: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_train_epochs": num_train_epochs,
        "learning_rate": learning_rate,
        "per_device_train_batch_size": per_device_train_batch_size,
        "per_device_eval_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "warmup_ratio": warmup_ratio,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "logging_steps": 10,
        "save_total_limit": 2,
        "fp16": True,
        "bf16": False,
        "gradient_checkpointing": True,
        "report_to": "none",
        "seed": seed,
        "remove_unused_columns": False,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
    }
    _set_eval_strategy(training_kwargs)

    training_args = TrainingArguments(**training_kwargs)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8,
        return_tensors="pt",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    trainer.train()
    eval_metrics = trainer.evaluate()

    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    data_volume.commit()
    artifact_volume.commit()

    metrics_path = output_dir / "metrics.json"
    metrics_payload = {
        "model_id": model_id,
        "run_name": run_name,
        "run_id": run_id,
        "train_file": train_file,
        "val_file": val_file,
        "use_lora": use_lora,
        "learning_rate": learning_rate,
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "max_length": max_length,
        "eval_metrics": eval_metrics,
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    artifact_volume.commit()

    return {
        "run_id": run_id,
        "artifact_dir": str(output_dir),
        "metrics_file": str(metrics_path),
        "eval_metrics": eval_metrics,
    }


@app.local_entrypoint()
def main(
    train_file: str = DEFAULT_TRAIN_FILE,
    val_file: str = DEFAULT_VAL_FILE,
    run_name: str = "ocsai2-gemma3-270m",
    local_data_dir: str = "",
    model_id: str = MODEL_ID,
    use_lora: bool = False,
    learning_rate: float = 2e-5,
    num_train_epochs: float = 2.0,
    per_device_train_batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    max_length: int = 384,
    save_steps: int = 500,
    eval_steps: int = 500,
    warmup_ratio: float = 0.03,
    seed: int = 42,
) -> None:
    data_dir = _resolve_data_dir(local_data_dir or None)
    _upload_split_files(data_dir, train_file, val_file)
    result = train_remote.remote(
        train_file=train_file,
        val_file=val_file,
        run_name=run_name,
        model_id=model_id,
        use_lora=use_lora,
        learning_rate=learning_rate,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_length=max_length,
        save_steps=save_steps,
        eval_steps=eval_steps,
        warmup_ratio=warmup_ratio,
        seed=seed,
    )

    print("Training completed.")
    print(json.dumps(result, indent=2))
