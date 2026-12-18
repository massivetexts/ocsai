"""Evaluate exact single-token open-weight OCSAI 2 checkpoints on Modal."""

from __future__ import annotations

import json
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ocsai2-open-single-token-eval"
BASE_MODEL_ID = "allenai/OLMo-2-0425-1B-Instruct"
DATA_VOLUME_NAME = "ocsai2-training-data"
ARTIFACT_VOLUME_NAME = "ocsai2-open-single-token-artifacts"
DEFAULT_TEST_FILE = "cluster_split_test_lg.jsonl"
SCORES = [score_int / 10 for score_int in range(10, 51)]

app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True)
artifact_volume = modal.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3.0,<2.7.0",
        "transformers>=4.51.0,<4.58.0",
        "peft>=0.15.0,<0.19.0",
        "accelerate>=0.33.0,<1.11.0",
        "pandas>=2.2.0,<3.1.0",
        "numpy>=1.26.0,<3.0.0",
        "scipy>=1.13.0,<1.16.0",
        "tqdm>=4.66.0,<5.0.0",
        "sentencepiece>=0.2.0",
        "jinja2>=3.1.0",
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


def _common_messages() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "You are a creativity judge, scoring tests of originality."},
        {"role": "user", "content": "PROMPT: box\nRESPONSE: `stack up to create stairs to high shelf`"},
    ]


def _single_token_score_ids(tokenizer) -> dict[float, int]:
    prompt_text = tokenizer.apply_chat_template(
        _common_messages(),
        tokenize=False,
        add_generation_prompt=True,
    )
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    out: dict[float, int] = {}
    for score_int in range(10, 51):
        score_text = str(score_int)
        full_ids = tokenizer(prompt_text + score_text, add_special_tokens=False)["input_ids"]
        cont = full_ids[len(prompt_ids):]
        if len(cont) != 1:
            raise ValueError(
                f"{tokenizer.name_or_path} does not support exact single-token score labels: "
                f"{score_text!r} -> {cont} -> {tokenizer.convert_ids_to_tokens(cont)}"
            )
        out[score_int / 10] = cont[0]
    return out


def _eval_impl(
    model_subdir: str,
    test_file: str,
    output_name: str,
    checkpoint_subdir: str,
    batch_size: int,
    max_length: int,
    top_probs: int,
    load_dtype: str,
    base_model_id: str,
    training_data_desc: str,
    validation_data_desc: str,
    test_data_desc: str,
    model_variant: str,
    suffix: str,
) -> dict[str, Any]:
    import numpy as np
    import pandas as pd
    import torch
    from peft import PeftModel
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

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source), trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    score_token_ids = _single_token_score_ids(tokenizer)

    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    if load_dtype not in dtype_map:
        raise ValueError(f"Unsupported load_dtype={load_dtype}. Expected one of {sorted(dtype_map)}")

    adapter_config_path = model_path / "adapter_config.json"
    if adapter_config_path.exists():
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
        base_model_name = adapter_config.get("base_model_name_or_path")
        if not base_model_name:
            raise ValueError(f"Adapter checkpoint missing base_model_name_or_path: {adapter_config_path}")
        base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            trust_remote_code=True,
            torch_dtype=dtype_map[load_dtype],
        )
        model = PeftModel.from_pretrained(base_model, str(model_path))
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            trust_remote_code=True,
            torch_dtype=dtype_map[load_dtype],
        )
    model.to("cuda")
    model.eval()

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

    for start in tqdm(range(0, len(all_messages), batch_size), desc="Evaluating"):
        batch_messages = all_messages[start:start + batch_size]
        prompt_texts = [
            tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            for msgs in batch_messages
        ]
        batch_inputs = tokenizer(
            prompt_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        batch_inputs = {k: v.to(model.device) for k, v in batch_inputs.items()}

        with torch.no_grad():
            outputs = model(**batch_inputs)
            logits = outputs.logits

        lengths = batch_inputs["attention_mask"].sum(dim=1) - 1
        row_logits = logits[torch.arange(logits.size(0), device=model.device), lengths]
        root_log_probs = torch.log_softmax(row_logits.float(), dim=-1).detach().cpu()

        for row_idx in range(len(batch_messages)):
            row_score_log_probs = [
                (score, float(root_log_probs[row_idx, token_id].item()))
                for score, token_id in score_token_ids.items()
            ]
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

    pred_col = "weighted_prediction" if top_probs > 0 else "prediction"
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
            f"Open single-token evaluation using {pred_col}. "
            f"{'Weighted@' + str(top_probs) if top_probs > 0 else 'Top-1 only'}."
        ),
        "overall": overall,
        "by_language": by_language,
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


@app.function(
    image=image,
    gpu="T4",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
)
def evaluate_remote_t4(**kwargs) -> dict[str, Any]:
    return _eval_impl(**kwargs)


@app.function(
    image=image,
    gpu="A10G",
    cpu=8,
    memory=65536,
    timeout=24 * 60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
)
def evaluate_remote_a10(**kwargs) -> dict[str, Any]:
    return _eval_impl(**kwargs)


@app.function(
    image=image,
    gpu="L40S",
    cpu=8,
    memory=65536,
    timeout=24 * 60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
)
def evaluate_remote_l40s(**kwargs) -> dict[str, Any]:
    return _eval_impl(**kwargs)


GPU_FUNCTIONS = {
    "t4": evaluate_remote_t4,
    "a10": evaluate_remote_a10,
    "l40s": evaluate_remote_l40s,
}


@app.local_entrypoint()
def main(
    model_subdir: str,
    test_file: str = DEFAULT_TEST_FILE,
    output_name: str = "ocsai2_open_single_token_eval_weighted5.csv",
    checkpoint_subdir: str = "",
    local_data_dir: str = "",
    download_dir: str = "",
    dual_targets_file: str = "",
    dual_output_name: str = "",
    gpu: str = "t4",
    batch_size: int = 64,
    max_length: int = 384,
    top_probs: int = 5,
    load_dtype: str = "float32",
    base_model_id: str = BASE_MODEL_ID,
    training_data_desc: str = "data/training/ocsai2/cluster_split_train_lg.jsonl",
    validation_data_desc: str = "data/training/ocsai2/cluster_split_val_lg.jsonl",
    test_data_desc: str = "data/training/ocsai2/cluster_split_test_lg.jsonl",
    model_variant: str = "open exact single-token model",
    suffix: str = "ocsai2-open-single-token",
) -> None:
    if gpu not in GPU_FUNCTIONS:
        raise ValueError(f"Unsupported gpu={gpu}. Expected one of {sorted(GPU_FUNCTIONS)}")

    data_dir = _resolve_data_dir(local_data_dir or None)
    _upload_test_file(data_dir, test_file)

    result = GPU_FUNCTIONS[gpu].remote(
        model_subdir=model_subdir,
        test_file=test_file,
        output_name=output_name,
        checkpoint_subdir=checkpoint_subdir,
        batch_size=batch_size,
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
            print(f"Dual eval saved to {local_dual_path}")
