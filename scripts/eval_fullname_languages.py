#!/usr/bin/env python3
"""Evaluate OCSAI 2 robustness to language representation in prompts.

Takes existing test JSONL files and replaces ISO 639-2 language codes
(e.g., "eng") with full language names (e.g., "English") in the LANGUAGE:
field, then runs evaluation to measure performance degradation.

This tests whether the model generalizes beyond the exact code format
it was trained on.

Usage:
    # Generate modified test files
    python scripts/eval_fullname_languages.py prepare \
        --test data/training/ocsai2/cluster_split_test_sm.jsonl \
        --output data/training/ocsai2/cluster_split_test_sm_fullnames.jsonl

    # Then evaluate with the standard evaluation script
    python scripts/evaluate_ocsai2.py \
        --model <model_id> \
        --test data/training/ocsai2/cluster_split_test_sm_fullnames.jsonl \
        --output data/results/ocsai2_sm_eval_fullnames.csv

    # Or do both in one step
    python scripts/eval_fullname_languages.py evaluate \
        --model <model_id> \
        --test data/training/ocsai2/cluster_split_test_sm.jsonl \
        --output data/results/ocsai2_sm_eval_fullnames.csv \
        --top-probs 5
"""

import argparse
import json
import re
import sys
from pathlib import Path

# ISO 639-2 codes used in OCSAI 2 training data -> full language names
ISO_TO_FULLNAME = {
    "ara": "Arabic",
    "chi": "Chinese",
    "dut": "Dutch",
    "eng": "English",
    "fre": "French",
    "ger": "German",
    "heb": "Hebrew",
    "ita": "Italian",
    "pol": "Polish",
    "rus": "Russian",
    "spa": "Spanish",
}

LANGUAGE_PATTERN = re.compile(r"(LANGUAGE:\s*)(\w+)")


def replace_language_codes(prompt: str) -> str:
    """Replace ISO 639-2 codes with full language names in the LANGUAGE: field."""
    def replacer(match):
        prefix = match.group(1)
        code = match.group(2).lower()
        fullname = ISO_TO_FULLNAME.get(code)
        if fullname:
            return prefix + fullname
        # Unknown code — leave as-is
        return match.group(0)
    return LANGUAGE_PATTERN.sub(replacer, prompt)


def transform_jsonl(input_path: Path, output_path: Path):
    """Read a test JSONL, replace language codes, write new JSONL."""
    n_replaced = 0
    n_total = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            ex = json.loads(line)
            n_total += 1
            for msg in ex["messages"]:
                if msg["role"] == "user":
                    original = msg["content"]
                    msg["content"] = replace_language_codes(original)
                    if msg["content"] != original:
                        n_replaced += 1
            fout.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"Transformed {n_replaced}/{n_total} prompts (wrote to {output_path})")
    return output_path


def cmd_prepare(args):
    input_path = Path(args.test)
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_stem(input_path.stem + "_fullnames")
    transform_jsonl(input_path, output_path)


def cmd_evaluate(args):
    """Prepare modified test file, then call evaluate_ocsai2.py."""
    import subprocess

    input_path = Path(args.test)
    # Create temp modified file
    tmp_path = input_path.with_stem(input_path.stem + "_fullnames")
    transform_jsonl(input_path, tmp_path)

    # Build evaluation command
    eval_cmd = [
        sys.executable, str(Path(__file__).parent / "evaluate_ocsai2.py"),
        "--model", args.model,
        "--test", str(tmp_path),
    ]
    if args.output:
        eval_cmd.extend(["--output", args.output])
    if args.top_probs:
        eval_cmd.extend(["--top-probs", str(args.top_probs)])
    if args.batch_size:
        eval_cmd.extend(["--batch-size", str(args.batch_size)])

    print(f"\nRunning: {' '.join(eval_cmd)}\n")
    subprocess.run(eval_cmd, check=True)


def cmd_compare(args):
    """Compare results from original vs full-name evaluation CSVs."""
    import numpy as np
    import pandas as pd
    from scipy.stats import pearsonr

    df_orig = pd.read_csv(args.original)
    df_full = pd.read_csv(args.fullnames)

    pred_col = "weighted_prediction" if "weighted_prediction" in df_orig.columns else "prediction"

    print(f"Prediction column: {pred_col}")
    print(f"Original results:  {len(df_orig)} rows")
    print(f"Fullname results:  {len(df_full)} rows")

    for label, df in [("Original (ISO codes)", df_orig), ("Full names", df_full)]:
        valid = df.dropna(subset=["target", pred_col])
        r, _ = pearsonr(valid["target"], valid[pred_col])
        rmse = np.sqrt(np.mean((valid["target"] - valid[pred_col]) ** 2))
        mae = np.mean(np.abs(valid["target"] - valid[pred_col]))
        print(f"\n--- {label} ---")
        print(f"  N:         {len(valid)}")
        print(f"  Pearson r: {r:.4f}")
        print(f"  RMSE:      {rmse:.4f}")
        print(f"  MAE:       {mae:.4f}")

    # Per-language comparison
    if "language" in df_orig.columns and "language" in df_full.columns:
        print(f"\n--- Per-language comparison ({pred_col}) ---")
        print(f"  {'Language':<12} {'ISO r':>8} {'Full r':>8} {'Delta':>8} {'n':>6}")
        for lang in sorted(df_orig["language"].dropna().unique()):
            g_orig = df_orig[df_orig["language"] == lang].dropna(subset=["target", pred_col])
            # In fullname results, language field will show the full name
            fullname = ISO_TO_FULLNAME.get(lang, lang)
            g_full = df_full[df_full["language"] == fullname].dropna(subset=["target", pred_col])
            if len(g_orig) >= 5 and len(g_full) >= 5:
                r_orig, _ = pearsonr(g_orig["target"], g_orig[pred_col])
                r_full, _ = pearsonr(g_full["target"], g_full[pred_col])
                delta = r_full - r_orig
                print(f"  {lang:<12} {r_orig:>8.3f} {r_full:>8.3f} {delta:>+8.3f} {len(g_orig):>6}")


def main():
    parser = argparse.ArgumentParser(
        description="Test OCSAI 2 robustness to language name format"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser("prepare", help="Create test JSONL with full language names")
    p_prep.add_argument("--test", required=True, help="Path to original test JSONL")
    p_prep.add_argument("--output", help="Output path (default: adds _fullnames suffix)")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Prepare and evaluate in one step")
    p_eval.add_argument("--model", required=True, help="Fine-tuned model ID")
    p_eval.add_argument("--test", required=True, help="Path to original test JSONL")
    p_eval.add_argument("--output", help="Output CSV path")
    p_eval.add_argument("--top-probs", type=int, default=0)
    p_eval.add_argument("--batch-size", type=int, default=50)

    # compare
    p_cmp = subparsers.add_parser("compare", help="Compare original vs fullname results")
    p_cmp.add_argument("--original", required=True, help="Original evaluation CSV")
    p_cmp.add_argument("--fullnames", required=True, help="Full-name evaluation CSV")

    args = parser.parse_args()
    if args.command == "prepare":
        cmd_prepare(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    elif args.command == "compare":
        cmd_compare(args)


if __name__ == "__main__":
    main()
