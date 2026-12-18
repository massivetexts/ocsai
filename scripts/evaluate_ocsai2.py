#!/usr/bin/env python3
"""Evaluate an OCSAI 2 fine-tuned model against test data.

Reads JSONL test files (which contain both prompts and ground truth scores),
sends prompts to the fine-tuned model, and computes correlation metrics.

Supports weighted probabilistic scoring via --top-probs, which collects the
top N log probabilities and computes a probability-weighted mean score
(see confidence-aware paper, Study 2).

Usage:
    # Standard (top-1) scoring
    python scripts/evaluate_ocsai2.py \
        --model ft:gpt-4o-mini-2024-07-18:peter-organisciak:ocsai2-sm:DEfy4EJq \
        --test data/training/ocsai2/cluster_split_test_sm.jsonl \
        --output data/results/ocsai2_sm_eval.csv

    # Weighted probabilistic scoring with top 5 contributors
    python scripts/evaluate_ocsai2.py \
        --model ft:gpt-4o-mini-2024-07-18:peter-organisciak:ocsai2-sm:DEfy4EJq \
        --test data/training/ocsai2/cluster_split_test_sm.jsonl \
        --top-probs 5 \
        --output data/results/ocsai2_sm_eval_weighted5.csv
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import openai
import pandas as pd
from scipy.stats import pearsonr
from tqdm.auto import tqdm


def load_test_data(jsonl_path: Path) -> pd.DataFrame:
    """Load test JSONL and extract prompts and ground truth scores."""
    records = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            ex = json.loads(line)
            msgs = ex["messages"]
            user_prompt = next(m["content"] for m in msgs if m["role"] == "user")
            gt_score = int(next(m["content"] for m in msgs if m["role"] == "assistant")) / 10
            sys_msg = next(m["content"] for m in msgs if m["role"] == "system")
            records.append({
                "sys_msg": sys_msg,
                "user_prompt": user_prompt,
                "target": gt_score,
            })
    return pd.DataFrame(records)


def weighted_score_from_logprobs(logprobs_list, top_n=5):
    """Compute weighted probabilistic score from log probabilities.

    Parses each candidate token as an integer on the 10-50 scale,
    converts log probs to probabilities, and returns the weighted mean
    and composite confidence (sum of contributing probabilities).
    """
    token_probs = []
    for token_logprob in logprobs_list:
        token = token_logprob.token
        log_prob = token_logprob.logprob
        try:
            score_int = int(token.strip())
            if 10 <= score_int <= 50:
                token_probs.append((score_int / 10, np.exp(log_prob)))
        except (ValueError, TypeError):
            continue

    if not token_probs:
        return None, None

    # Take top_n contributors
    token_probs = token_probs[:top_n]
    scores, weights = zip(*token_probs)
    weighted = np.average(scores, weights=weights)
    confidence = sum(weights)
    return round(weighted, 4), round(confidence, 4)


def score_batch(client: openai.OpenAI, model_id: str, df: pd.DataFrame,
                batch_size: int = 50, top_probs: int = 0):
    """Score all prompts, returning predictions. If top_probs > 0,
    also returns weighted scores and confidence."""
    predictions = []
    weighted_predictions = []
    confidences = []
    n_errors = 0

    use_logprobs = top_probs > 0

    for i in tqdm(range(0, len(df), batch_size), desc="Scoring"):
        batch = df.iloc[i:i + batch_size]
        for _, row in batch.iterrows():
            try:
                kwargs = dict(
                    model=model_id,
                    messages=[
                        {"role": "system", "content": row["sys_msg"]},
                        {"role": "user", "content": row["user_prompt"]},
                    ],
                    temperature=0,
                    max_tokens=1,
                )
                if use_logprobs:
                    kwargs["logprobs"] = True
                    kwargs["top_logprobs"] = min(top_probs, 20)

                response = client.chat.completions.create(**kwargs)
                choice = response.choices[0]
                content = choice.message.content.strip()
                score = int(content) / 10
                predictions.append(score)

                if use_logprobs and choice.logprobs and choice.logprobs.content:
                    top_logprobs = choice.logprobs.content[0].top_logprobs
                    w_score, w_conf = weighted_score_from_logprobs(top_logprobs, top_n=top_probs)
                    weighted_predictions.append(w_score)
                    confidences.append(w_conf)
                elif use_logprobs:
                    weighted_predictions.append(None)
                    confidences.append(None)

            except (ValueError, TypeError):
                predictions.append(None)
                if use_logprobs:
                    weighted_predictions.append(None)
                    confidences.append(None)
                n_errors += 1

    if n_errors > 0:
        print(f"  Parse errors: {n_errors}/{len(df)} ({n_errors/len(df):.1%})")

    if use_logprobs:
        return predictions, weighted_predictions, confidences
    return predictions


def evaluate(targets, predictions, label=""):
    """Compute evaluation metrics for a pair of series."""
    valid = pd.DataFrame({"target": targets, "prediction": predictions}).dropna()
    if len(valid) < 3:
        return None
    r, p = pearsonr(valid["target"], valid["prediction"])
    rmse = np.sqrt(np.mean((valid["target"] - valid["prediction"]) ** 2))
    mae = np.mean(np.abs(valid["target"] - valid["prediction"]))
    return {
        "label": label,
        "n": len(valid),
        "pearson_r": round(r, 4),
        "p_value": p,
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
    }


def print_metrics(metrics, header="Results"):
    if metrics is None:
        print(f"\n--- {header}: insufficient data ---")
        return
    print(f"\n--- {header} ---")
    print(f"N:         {metrics['n']}")
    print(f"Pearson r: {metrics['pearson_r']}")
    print(f"RMSE:      {metrics['rmse']}")
    print(f"MAE:       {metrics['mae']}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate OCSAI 2 fine-tuned model")
    parser.add_argument("--model", required=True, help="Fine-tuned model ID")
    parser.add_argument("--test", required=True, help="Path to test JSONL file")
    parser.add_argument("--output", help="Path to save results CSV (optional)")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--top-probs", type=int, default=0,
                        help="Number of top log probabilities for weighted scoring (0=disabled, max 20)")
    args = parser.parse_args()

    test_path = Path(args.test)
    if not test_path.exists():
        print(f"Error: test file not found: {test_path}", file=sys.stderr)
        sys.exit(1)

    client = openai.OpenAI()

    print(f"Model:      {args.model}")
    print(f"Test file:  {test_path}")
    print(f"Top probs:  {args.top_probs or 'disabled (top-1 only)'}")

    # Load test data
    df = load_test_data(test_path)
    print(f"Test examples: {len(df)}")

    # Score
    if args.top_probs > 0:
        preds, w_preds, confs = score_batch(
            client, args.model, df, batch_size=args.batch_size, top_probs=args.top_probs
        )
        df["prediction"] = preds
        df["weighted_prediction"] = w_preds
        df["confidence"] = confs
    else:
        df["prediction"] = score_batch(client, args.model, df, batch_size=args.batch_size)

    # Evaluate top-1
    top1_metrics = evaluate(df["target"], df["prediction"], label="top-1")
    print_metrics(top1_metrics, "Top-1 Scoring")

    # Evaluate weighted
    if args.top_probs > 0:
        w_metrics = evaluate(df["target"], df["weighted_prediction"],
                             label=f"weighted@{args.top_probs}")
        print_metrics(w_metrics, f"Weighted Probabilistic Scoring (@{args.top_probs})")

        # Confidence stats
        valid_conf = df["confidence"].dropna()
        if len(valid_conf) > 0:
            print(f"  Mean confidence:   {valid_conf.mean():.3f}")
            print(f"  Median confidence: {valid_conf.median():.3f}")

    # Break down by language
    df["language"] = df["user_prompt"].str.extract(r"LANGUAGE:\s*(\w+)")
    df["task_type"] = df["user_prompt"].str.extract(r"TASK:\s*(\w+)")
    pred_col = "weighted_prediction" if args.top_probs > 0 else "prediction"
    lang_groups = df.dropna(subset=[pred_col, "language"]).groupby("language")
    if len(lang_groups) > 1:
        print(f"\n--- By Language ({pred_col}) ---")
        for lang, group in sorted(lang_groups, key=lambda x: -len(x[1])):
            if len(group) >= 5:
                r, _ = pearsonr(group["target"], group[pred_col])
                print(f"  {lang}: r={r:.3f} (n={len(group)})")

    # Save
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)
        print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
