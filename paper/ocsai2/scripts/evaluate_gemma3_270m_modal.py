"""Evaluate a Modal-trained Gemma OCSAI 2 checkpoint.

This mirrors the existing OCSAI 2 evaluation flow:
- reads the JSONL test split
- scores top-1 and optional weighted@N predictions
- writes a per-example CSV
- writes a metadata JSON summary compatible with existing result files

Example:
    modal run scripts/evaluate_gemma3_270m_modal.py \
      --model-subdir ocsai2-gemma3-270m-main-20260313-024029 \
      --test-file cluster_split_test_lg.jsonl \
      --top-probs 5 \
      --output-name ocsai2_lg_gemma270m_eval_weighted5.csv \
      --download-dir ../../data/results
"""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ocsai2-gemma3-270m-eval"
BASE_MODEL_ID = "google/gemma-3-270m-it"
DATA_VOLUME_NAME = "ocsai2-training-data"
ARTIFACT_VOLUME_NAME = "ocsai2-gemma3-artifacts"
DEFAULT_TEST_FILE = "cluster_split_test_lg.jsonl"

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
artifact_volume = modal.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0,<2.7.0",
        "transformers>=4.51.0,<4.58.0",
        "accelerate>=0.33.0,<1.11.0",
        "pandas>=2.2.0,<3.1.0",
        "numpy>=1.26.0,<3.0.0",
        "scipy>=1.13.0,<1.16.0",
        "tqdm>=4.66.0,<5.0.0",
        "sentencepiece>=0.2.0",
    )
)


def _guess_local_training_data_dir() -> Path:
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


def _upload_test_file(local_data_dir: Path, test_file: str) -> None:
    local_test = local_data_dir / test_file
    if not local_test.exists():
        raise FileNotFoundError(f"Missing test file: {local_test}")
    with data_volume.batch_upload(force=True) as batch:
        batch.put_file(str(local_test), f"/{test_file}")


def _guess_repo_root() -> Path:
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "scripts" / "dual_target_eval.py").exists():
            return parent
    raise FileNotFoundError("Could not find repo root containing scripts/dual_target_eval.py")


def _derive_dual_output_name(output_name: str) -> str:
    if "_eval_" in output_name:
        return output_name.replace("_eval_", "_dual_eval_", 1)
    if output_name.endswith("_eval.csv"):
        return output_name.replace("_eval.csv", "_dual_eval.csv")
    if output_name.endswith(".csv"):
        return output_name[:-4] + "_dual.csv"
    return output_name + "_dual.csv"


def _preferred_prediction_column(csv_path: Path) -> str:
    import csv

    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            return "prediction"
        if "weighted_prediction" not in reader.fieldnames:
            return "prediction"
        for row in reader:
            value = (row.get("weighted_prediction") or "").strip()
            if value:
                return "weighted_prediction"
    return "prediction"


def _score_token_mapping() -> dict[float, str]:
    return {score_int / 10: f"{score_int / 10:.1f}" for score_int in range(10, 51)}


def _latest_checkpoint_dir(model_root: Path) -> Path | None:
    checkpoints = []
    for path in model_root.glob("checkpoint-*"):
        try:
            step = int(path.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        checkpoints.append((step, path))
    if not checkpoints:
        return None
    checkpoints.sort()
    return checkpoints[-1][1]


@app.function(
    image=image,
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
)
def evaluate_remote(
    model_subdir: str,
    test_file: str = DEFAULT_TEST_FILE,
    output_name: str = "ocsai2_lg_gemma270m_eval_weighted5.csv",
    checkpoint_subdir: str = "",
    batch_size: int = 32,
    prefix_batch_size: int = 4,
    max_length: int = 384,
    top_probs: int = 5,
    load_dtype: str = "float32",
    base_model_id: str = BASE_MODEL_ID,
    training_data_desc: str = "data/training/ocsai2/cluster_split_train_lg.jsonl (155,612 examples)",
    validation_data_desc: str = "data/training/ocsai2/cluster_split_val_lg.jsonl (4,744 examples)",
    test_data_desc: str = "data/training/ocsai2/cluster_split_test_lg.jsonl (14,486 examples)",
    model_variant: str = "gemma-3-270m-it (full cross-lingual training)",
    suffix: str = "ocsai2-gemma3-270m",
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import torch
    from scipy.stats import pearsonr
    from tqdm.auto import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_path = Path("/data") / test_file
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found in volume: {test_path}")

    model_root = Path("/artifacts") / model_subdir
    if not model_root.exists():
        raise FileNotFoundError(f"Model subdir not found: {model_root}")
    volume_model_root = Path("/") / model_subdir

    model_path = model_root / checkpoint_subdir if checkpoint_subdir else model_root
    if (
        not checkpoint_subdir
        and model_path.exists()
        and not (model_path / "model.safetensors").exists()
        and not (model_path / "pytorch_model.bin").exists()
    ):
        latest_checkpoint = _latest_checkpoint_dir(model_root)
        if latest_checkpoint is not None:
            model_path = latest_checkpoint
    if not model_path.exists():
        raise FileNotFoundError(f"Model path not found: {model_path}")

    tokenizer_source = model_root
    if not (tokenizer_source / "tokenizer.model").exists() and not (tokenizer_source / "tokenizer.json").exists():
        tokenizer_source = model_path

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if load_dtype not in dtype_map:
        raise ValueError(f"Unsupported load_dtype={load_dtype}. Expected one of {sorted(dtype_map)}")

    # The smoke checkpoint produced NaN logits when loaded in float16 on T4,
    # while the same weights were stable in float32.
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=dtype_map[load_dtype],
    )
    model.to("cuda")
    model.eval()

    candidate_scores = [score_int / 10 for score_int in range(10, 51)]
    candidate_score_tokens = _score_token_mapping()

    def probability_scores(score_log_probs: list[tuple[float, float]]) -> tuple[float | None, float | None]:
        filtered = [(score, log_prob) for score, log_prob in score_log_probs if np.isfinite(log_prob)]
        if not filtered:
            return None, None
        scores, log_weights = zip(*filtered)
        max_log_weight = max(log_weights)
        weights = [float(np.exp(log_weight - max_log_weight)) for log_weight in log_weights]
        weighted = float(np.average(scores, weights=weights))
        confidence = float(np.exp(max_log_weight) * sum(weights))
        return round(weighted, 4), round(confidence, 4)

    records: list[dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            records.append(
                {
                    "sys_msg": next(m["content"] for m in msgs if m["role"] == "system"),
                    "user_prompt": next(m["content"] for m in msgs if m["role"] == "user"),
                    "target": int(next(m["content"] for m in msgs if m["role"] == "assistant")) / 10,
                }
            )
    df = pd.DataFrame(records)

    def evaluate_metrics(targets, predictions) -> dict[str, Any] | None:
        valid = pd.DataFrame({"target": targets, "prediction": predictions}).dropna()
        if len(valid) < 3:
            return None
        r, p = pearsonr(valid["target"], valid["prediction"])
        rmse = float(np.sqrt(np.mean((valid["target"] - valid["prediction"]) ** 2)))
        mae = float(np.mean(np.abs(valid["target"] - valid["prediction"])))
        return {
            "n": int(len(valid)),
            "pearson_r": round(float(r), 4),
            "p_value": float(p),
            "rmse": round(rmse, 4),
            "mae": round(mae, 4),
        }

    predictions: list[float | None] = []
    weighted_predictions: list[float | None] = []
    confidences: list[float | None] = []

    all_messages = [
        [
            {"role": "system", "content": row["sys_msg"]},
            {"role": "user", "content": row["user_prompt"]},
        ]
        for _, row in df.iterrows()
    ]
    candidate_token_ids: dict[float, tuple[int, ...]] | None = None
    candidate_prefixes: list[tuple[int, ...]] = []

    for start in tqdm(range(0, len(all_messages), batch_size), desc="Evaluating"):
        batch_messages = all_messages[start:start + batch_size]
        prompt_texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in batch_messages
        ]

        if candidate_token_ids is None:
            sample_prompt_text = prompt_texts[0]
            sample_prompt_ids = tokenizer(
                sample_prompt_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            candidate_token_ids = {}
            for score in candidate_scores:
                score_token = candidate_score_tokens[score]
                full_ids = tokenizer(
                    sample_prompt_text + score_token,
                    add_special_tokens=False,
                    truncation=True,
                    max_length=max_length,
                )["input_ids"]
                token_ids = tuple(full_ids[len(sample_prompt_ids):])
                candidate_token_ids[score] = token_ids

            if any(len(token_ids) == 0 for token_ids in candidate_token_ids.values()):
                raise ValueError("At least one score candidate tokenized to an empty continuation.")
            candidate_prefixes = sorted(
                {
                    token_ids[:prefix_len]
                    for token_ids in candidate_token_ids.values()
                    for prefix_len in range(1, len(token_ids))
                },
                key=lambda prefix: (len(prefix), prefix),
            )

        batch_inputs = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        batch_inputs = {k: v.to(model.device) for k, v in batch_inputs.items()}
        batch_size_actual = batch_inputs["input_ids"].shape[0]
        prompt_sequences = []
        for row_idx in range(batch_size_actual):
            seq_len = int(batch_inputs["attention_mask"][row_idx].sum().item())
            prompt_sequences.append(batch_inputs["input_ids"][row_idx, :seq_len].tolist())

        with torch.no_grad():
            outputs = model(**batch_inputs)
            logits = outputs.logits

        lengths = batch_inputs["attention_mask"].sum(dim=1) - 1
        row_logits = logits[torch.arange(logits.size(0), device=model.device), lengths]
        root_log_probs = torch.log_softmax(row_logits.float(), dim=-1).detach().cpu()
        prefix_log_probs: dict[tuple[int, ...], torch.Tensor] = {(): root_log_probs}

        for prefix in candidate_prefixes:
            prefix_log_prob_chunks: list[torch.Tensor] = []
            for chunk_start in range(0, batch_size_actual, prefix_batch_size):
                chunk_prompt_sequences = prompt_sequences[chunk_start:chunk_start + prefix_batch_size]
                prefix_features = [
                    {
                        "input_ids": prompt_sequence + list(prefix),
                        "attention_mask": [1] * (len(prompt_sequence) + len(prefix)),
                    }
                    for prompt_sequence in chunk_prompt_sequences
                ]
                prefix_batch = tokenizer.pad(
                    prefix_features,
                    padding=True,
                    return_tensors="pt",
                    pad_to_multiple_of=8,
                )
                prefix_batch = {k: v.to(model.device) for k, v in prefix_batch.items()}
                with torch.no_grad():
                    prefix_outputs = model(**prefix_batch)
                prefix_lengths = prefix_batch["attention_mask"].sum(dim=1) - 1
                prefix_logits = prefix_outputs.logits[
                    torch.arange(prefix_outputs.logits.size(0), device=model.device),
                    prefix_lengths,
                ]
                prefix_log_prob_chunks.append(torch.log_softmax(prefix_logits.float(), dim=-1).detach().cpu())
            prefix_log_probs[prefix] = torch.cat(prefix_log_prob_chunks, dim=0)

        candidate_log_prob_tensors: dict[float, torch.Tensor] = {}
        for score, token_ids in candidate_token_ids.items():
            total_log_probs = torch.zeros(batch_size_actual, dtype=torch.float32)
            prefix: tuple[int, ...] = ()
            for token_id in token_ids:
                total_log_probs += prefix_log_probs[prefix][:, token_id]
                prefix = prefix + (token_id,)
            candidate_log_prob_tensors[score] = total_log_probs

        for row_idx in range(len(batch_messages)):
            row_score_log_probs = []
            for score, log_prob_tensor in candidate_log_prob_tensors.items():
                row_score_log_probs.append((score, float(log_prob_tensor[row_idx].item())))
            row_score_log_probs.sort(key=lambda pair: pair[1], reverse=True)
            predictions.append(row_score_log_probs[0][0])

            if top_probs > 0:
                weighted, confidence = probability_scores(row_score_log_probs[:top_probs])
                weighted_predictions.append(weighted)
                confidences.append(confidence)

    df["prediction"] = predictions
    if top_probs > 0:
        df["weighted_prediction"] = weighted_predictions
        df["confidence"] = confidences

    df["language"] = df["user_prompt"].str.extract(r"LANGUAGE:\s*(\w+)")
    df["task_type"] = df["user_prompt"].str.extract(r"TASK:\s*(\w+)")

    weighted_available = top_probs > 0 and df["weighted_prediction"].notna().any()
    pred_col = "weighted_prediction" if weighted_available else "prediction"
    overall = evaluate_metrics(df["target"], df[pred_col])

    by_language: dict[str, dict[str, Any]] = {}
    for lang, group in sorted(df.dropna(subset=[pred_col, "language"]).groupby("language"), key=lambda x: -len(x[1])):
        if len(group) < 5:
            continue
        r, _ = pearsonr(group["target"], group[pred_col])
        by_language[lang] = {"r": round(float(r), 4), "n": int(len(group))}

    eval_dir = model_root / "eval"
    volume_eval_dir = volume_model_root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    output_path = eval_dir / output_name
    df.to_csv(output_path, index=False)

    metadata_name = re.sub(r"\.csv$", ".metadata.json", output_name)
    metadata_path = eval_dir / metadata_name

    metadata: dict[str, Any] = {
        "model_id": str(model_path),
        "base_model": base_model_id,
        "training_data": training_data_desc,
        "validation_data": validation_data_desc,
        "test_data": test_data_desc,
        "model_variant": model_variant,
        "ocsai_version": "2.0",
        "suffix": suffix,
        "date": datetime.now(timezone.utc).date().isoformat(),
        "evaluation": (
            f"weighted@{top_probs} (top {top_probs} log probabilities, probability-weighted mean)"
            if weighted_available
            else "top-1"
        ),
        "results": {
            "overall": {
                "r": overall["pearson_r"],
                "rmse": overall["rmse"],
                "mae": overall["mae"],
                "mean_confidence": round(float(df["confidence"].dropna().mean()), 3) if weighted_available and df["confidence"].notna().any() else None,
                "n": overall["n"],
            } if overall else None,
            "by_language": by_language,
        },
        "notes": (
            "Gemma 3 270M evaluation on Modal artifact volume. "
            "Prediction columns and metrics are aligned to the standard OCSAI 2 evaluation outputs. "
            + ("Weighted scoring unavailable for this checkpoint; metadata fell back to top-1 predictions." if top_probs > 0 and not weighted_available else "")
        ),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    artifact_volume.commit()

    return {
        "output_csv": str(volume_eval_dir / output_name),
        "output_metadata": str(volume_eval_dir / metadata_name),
        "pred_col": pred_col,
        "overall": overall,
        "by_language": by_language,
    }


@app.local_entrypoint()
def main(
    model_subdir: str,
    test_file: str = DEFAULT_TEST_FILE,
    output_name: str = "ocsai2_lg_gemma270m_eval_weighted5.csv",
    checkpoint_subdir: str = "",
    local_data_dir: str = "",
    download_dir: str = "",
    dual_targets_file: str = "",
    dual_output_name: str = "",
    batch_size: int = 32,
    prefix_batch_size: int = 4,
    max_length: int = 384,
    top_probs: int = 5,
    load_dtype: str = "float32",
    base_model_id: str = BASE_MODEL_ID,
    training_data_desc: str = "data/training/ocsai2/cluster_split_train_lg.jsonl (155,612 examples)",
    validation_data_desc: str = "data/training/ocsai2/cluster_split_val_lg.jsonl (4,744 examples)",
    test_data_desc: str = "data/training/ocsai2/cluster_split_test_lg.jsonl (14,486 examples)",
    model_variant: str = "gemma-3-270m-it (full cross-lingual training)",
    suffix: str = "ocsai2-gemma3-270m",
) -> None:
    data_dir = _resolve_data_dir(local_data_dir or None)
    _upload_test_file(data_dir, test_file)

    result = evaluate_remote.remote(
        model_subdir=model_subdir,
        test_file=test_file,
        output_name=output_name,
        checkpoint_subdir=checkpoint_subdir,
        batch_size=batch_size,
        prefix_batch_size=prefix_batch_size,
        max_length=max_length,
        top_probs=top_probs,
        load_dtype=load_dtype,
        base_model_id=base_model_id,
        training_data_desc=training_data_desc,
        validation_data_desc=validation_data_desc,
        test_data_desc=test_data_desc,
        model_variant=model_variant,
        suffix=suffix,
    )

    print(json.dumps(result, indent=2))

    if download_dir:
        local_out_dir = Path(download_dir).expanduser().resolve()
        local_out_dir.mkdir(parents=True, exist_ok=True)
        local_csv_path = local_out_dir / Path(result["output_csv"]).name
        local_metadata_path = local_out_dir / Path(result["output_metadata"]).name
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                "--force",
                ARTIFACT_VOLUME_NAME,
                result["output_csv"],
                str(local_csv_path),
            ],
            check=True,
        )
        subprocess.run(
            [
                "modal",
                "volume",
                "get",
                "--force",
                ARTIFACT_VOLUME_NAME,
                result["output_metadata"],
                str(local_metadata_path),
            ],
            check=True,
        )

        if dual_targets_file:
            repo_root = _guess_repo_root()
            dual_targets_path = data_dir / dual_targets_file
            if not dual_targets_path.exists():
                raise FileNotFoundError(f"Missing dual-target CSV: {dual_targets_path}")

            local_dual_path = local_out_dir / (dual_output_name or _derive_dual_output_name(local_csv_path.name))
            pred_col = _preferred_prediction_column(local_csv_path)
            subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    str(repo_root / "scripts" / "dual_target_eval.py"),
                    "--eval",
                    str(local_csv_path),
                    "--dual-targets",
                    str(dual_targets_path),
                    "--output",
                    str(local_dual_path),
                    "--pred-col",
                    pred_col,
                ],
                check=True,
            )
            subprocess.run(
                [
                    "uv",
                    "run",
                    "python",
                    str(Path(__file__).resolve().with_name("finalize_ocsai2_metadata.py")),
                    "--metadata",
                    str(local_metadata_path),
                    "--dual-eval",
                    str(local_dual_path),
                    "--pred-col",
                    pred_col,
                ],
                check=True,
            )
