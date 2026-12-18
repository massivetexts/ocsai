"""Debug a Modal-trained Gemma checkpoint with raw generations and candidate scores.

This is a narrow diagnostic tool for checking whether a checkpoint is truly
collapsed or whether the evaluation scorer is misaligned with generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import modal

APP_NAME = "ocsai2-gemma3-270m-debug"
DATA_VOLUME_NAME = "ocsai2-training-data"
ARTIFACT_VOLUME_NAME = "ocsai2-gemma3-artifacts"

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
        "sentencepiece>=0.2.0",
    )
)


def _score_token_mapping() -> dict[float, str]:
    return {score_int / 10: f"{score_int / 10:.1f}" for score_int in range(10, 51)}


@app.function(
    image=image,
    gpu="T4",
    cpu=4,
    memory=16384,
    timeout=60 * 60,
    volumes={"/data": data_volume, "/artifacts": artifact_volume},
)
def debug_remote(
    model_subdir: str,
    test_file: str,
    checkpoint_subdir: str = "",
    max_examples: int = 8,
    max_length: int = 384,
    generation_tokens: int = 6,
    load_dtype: str = "float16",
) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    test_path = Path("/data") / test_file
    model_root = Path("/artifacts") / model_subdir
    model_path = model_root / checkpoint_subdir if checkpoint_subdir else model_root
    tokenizer_source = model_root
    if not (tokenizer_source / "tokenizer.model").exists() and not (tokenizer_source / "tokenizer.json").exists():
        tokenizer_source = model_path

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_source))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype_map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
    }
    torch_dtype = dtype_map[load_dtype]

    model = AutoModelForCausalLM.from_pretrained(str(model_path), dtype=torch_dtype)
    model.to("cuda")
    model.eval()

    nan_params = 0
    inf_params = 0
    total_params = 0
    with torch.no_grad():
        for param in model.parameters():
            total_params += param.numel()
            nan_params += int(torch.isnan(param).sum().item())
            inf_params += int(torch.isinf(param).sum().item())

    rows: list[dict[str, Any]] = []
    with test_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_examples:
                break
            ex = json.loads(line)
            msgs = ex["messages"]
            sys_msg = next(m["content"] for m in msgs if m["role"] == "system")
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            target = int(next(m["content"] for m in msgs if m["role"] == "assistant")) / 10
            rows.append({"sys_msg": sys_msg, "user_prompt": user_prompt, "target": target})

    candidate_text = _score_token_mapping()
    candidate_scores = sorted(candidate_text)

    results: list[dict[str, Any]] = []
    for row in rows:
        messages = [
            {"role": "system", "content": row["sys_msg"]},
            {"role": "user", "content": row["user_prompt"]},
        ]
        prompt_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_inputs = tokenizer(
            prompt_text,
            add_special_tokens=False,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        prompt_inputs = {k: v.to(model.device) for k, v in prompt_inputs.items()}

        with torch.no_grad():
            generated = model.generate(
                **prompt_inputs,
                max_new_tokens=generation_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                pad_token_id=tokenizer.eos_token_id,
            )
            prompt_len = prompt_inputs["input_ids"].shape[1]
            raw_completion = tokenizer.decode(
                generated[0, prompt_len:],
                skip_special_tokens=False,
            )

            next_logits = model(**prompt_inputs).logits[:, -1, :]
            next_log_probs = torch.log_softmax(next_logits.float(), dim=-1)[0].detach().cpu()

        candidate_debug: list[tuple[float, float, list[str]]] = []
        for score in candidate_scores:
            full_ids = tokenizer(
                prompt_text + candidate_text[score],
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=False,
                truncation=True,
                max_length=max_length,
            )["input_ids"]
            continuation_ids = full_ids[len(prompt_ids):]
            if not continuation_ids:
                continue
            total_log_prob = 0.0
            prefix_ids = prompt_ids[:]
            for token_id in continuation_ids:
                prefix_tensor = torch.tensor([prefix_ids], device=model.device)
                with torch.no_grad():
                    prefix_logits = model(input_ids=prefix_tensor).logits[:, -1, :]
                    prefix_log_probs = torch.log_softmax(prefix_logits.float(), dim=-1)[0]
                total_log_prob += float(prefix_log_probs[token_id].item())
                prefix_ids.append(token_id)
            candidate_debug.append(
                (
                    score,
                    total_log_prob,
                    tokenizer.convert_ids_to_tokens(continuation_ids),
                )
            )
        candidate_debug.sort(key=lambda item: item[1], reverse=True)

        top_tokens = torch.topk(next_log_probs, k=10)
        next_token_debug = [
            {
                "token_id": int(token_id),
                "token": tokenizer.convert_ids_to_tokens([int(token_id)])[0],
                "log_prob": round(float(log_prob), 4),
            }
            for log_prob, token_id in zip(top_tokens.values.tolist(), top_tokens.indices.tolist())
        ]

        results.append(
            {
                "load_dtype": load_dtype,
                "nan_params": nan_params,
                "inf_params": inf_params,
                "total_params": total_params,
                "target": row["target"],
                "raw_completion": raw_completion,
                "candidate_top5": [
                    {
                        "score": score,
                        "log_prob": round(log_prob, 4),
                        "tokens": tokens,
                    }
                    for score, log_prob, tokens in candidate_debug[:5]
                ],
                "next_token_top10": next_token_debug,
                "prompt_tail": prompt_text[-180:],
            }
        )

    return results


@app.local_entrypoint()
def main(
    model_subdir: str,
    test_file: str = "cluster_split_test_sm.jsonl",
    checkpoint_subdir: str = "",
    max_examples: int = 8,
    max_length: int = 384,
    generation_tokens: int = 6,
    load_dtype: str = "float16",
) -> None:
    results = debug_remote.remote(
        model_subdir=model_subdir,
        test_file=test_file,
        checkpoint_subdir=checkpoint_subdir,
        max_examples=max_examples,
        max_length=max_length,
        generation_tokens=generation_tokens,
        load_dtype=load_dtype,
    )
    print(json.dumps(results, indent=2, ensure_ascii=True))
