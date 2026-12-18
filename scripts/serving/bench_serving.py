"""Measure a deployed `ocsai2_vllm_modal.py` server: cold start, warm latency, throughput, and
agreement with the saved paper eval. Spends Modal money: run only under an approved cap.

    # deploy with a short idle window so cold starts can be forced
    OCSAI_VARIANT=gemma4_12b/fp8 OCSAI_GPU=L4 OCSAI_SCALEDOWN_S=10 modal deploy scripts/serving/ocsai2_vllm_modal.py
    uv run --with modal --with pandas python scripts/serving/bench_serving.py --model gemma4_12b \
        --variants gemma4_12b/fp8 --out data/results/serving/bench_gemma4_l4.json
    modal app stop ocsai2-serve

Agreement: the same `--n` test rows (seed 0) as `ocsai2_vllm_modal.py::reference`, compared on
weighted@5 (1-5 scale) with the saved `ocsai2_lg_<tag>_eval_weighted5.csv` (the paper numbers)
and, if given, the reference JSON.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_DATA = Path.home() / "workprojects/ocs/ocsai-py/data"
TEST = REPO_DATA / "training/ocsai2/cluster_split_test_lg.jsonl"
SAVED = {"gemma4_12b": REPO_DATA / "results/ocsai2_lg_gemma4_12b_lora64_eval_weighted5.csv",
         "qwen35_9b": REPO_DATA / "results/ocsai2_lg_qwen35_9b_lora64_eval_weighted5.csv"}


def agreement(a, b) -> dict:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return {"r": float(np.corrcoef(a, b)[0, 1]), "rmse": float(np.sqrt(((a - b) ** 2).mean())),
            "max_abs": float(np.abs(a - b).max()), "n": int(len(a))}


def main() -> None:
    import modal

    ap = argparse.ArgumentParser()
    ap.add_argument("--app", default="ocsai2-serve")
    ap.add_argument("--model", default="gemma4_12b")
    ap.add_argument("--variants", default="gemma4_12b/fp8", help="comma-separated <model>/<scheme>")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--throughput-rows", type=int, default=1000)
    ap.add_argument("--cold-starts", type=int, default=3)
    ap.add_argument("--idle-s", type=float, default=40.0, help="wait > scaledown window + margin")
    ap.add_argument("--cold-only", action="store_true", help="measure cold starts only")
    ap.add_argument("--reference", default="", help="JSON from ::reference (optional)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [json.loads(x) for x in TEST.open()]
    saved = pd.read_csv(SAVED[args.model])
    idx = sorted(random.Random(0).sample(range(len(rows)), args.n))
    thr_idx = random.Random(1).sample(range(len(rows)), args.throughput_rows)
    msgs = lambda ii: [rows[i]["messages"][:-1] for i in ii]  # noqa: E731
    Scorer = modal.Cls.from_name(args.app, "Scorer")
    result = {"app": args.app, "model": args.model, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "variants": {}}
    ref = None
    if args.reference:
        ref = pd.DataFrame(json.loads(Path(args.reference).read_text())).set_index("row")

    for v in args.variants.split(","):
        s = Scorer(variant=v)
        res = {}
        # cold starts: wait out the idle window, then time a ping end to end
        colds = []
        for _ in range(args.cold_starts):
            time.sleep(args.idle_s)
            t0 = time.time()
            p = s.ping.remote()
            colds.append({"wall_s": time.time() - t0, "start_seconds": p["start_seconds"],
                          "from_snapshot": p["from_snapshot"], "warm_for_s": p["warm_for_s"],
                          "engine_age_s": p.get("engine_age_s"), "load_seconds": p.get("load_seconds")})
        res["cold_start"] = colds
        print(json.dumps(colds, indent=1), flush=True)
        if args.cold_only:
            result["variants"][v] = res
            continue
        # warm: one response, ten times
        lat = []
        for i in range(10):
            t0 = time.time()
            s.score.remote(msgs([idx[i]]))
            lat.append(time.time() - t0)
        res["warm_one_response_s"] = {"median": statistics.median(lat), "max": max(lat), "all": lat}
        # throughput: one call of N rows, and N rows as OCS sends them (sequential chunks of 20)
        t0 = time.time()
        out = s.score.remote(msgs(thr_idx))
        res["throughput_one_call"] = {"rows": len(thr_idx), "wall_s": time.time() - t0,
                                      "server_s": out["seconds"], "rows_per_s_server": len(thr_idx) / out["seconds"]}
        t0 = time.time()
        for k in range(0, len(thr_idx), 20):
            s.score.remote(msgs(thr_idx[k:k + 20]))
        res["throughput_ocs_chunks_of_20"] = {"rows": len(thr_idx), "wall_s": time.time() - t0}
        # agreement on the sampled rows
        got = s.score.remote(msgs(idx))["scores"]
        w5 = [g["weighted5"] for g in got]
        res["readout_paths"] = pd.Series([g["readout"] for g in got]).value_counts().to_dict()
        res["vs_saved_eval"] = agreement(w5, saved.loc[idx, "weighted_prediction"])
        top1 = zip(got, saved.loc[idx, "prediction"])
        res["top1_agreement_saved"] = float(np.mean([g["top"] == p for g, p in top1]))
        res["vs_human_target"] = agreement(w5, saved.loc[idx, "target"])
        res["saved_vs_human_target_same_rows"] = agreement(saved.loc[idx, "weighted_prediction"],
                                                           saved.loc[idx, "target"])
        if ref is not None:
            res["vs_reference_bf16_transformers"] = agreement(w5, ref.loc[idx, "weighted5"])
            res["weighted41_vs_reference"] = agreement([g["weighted"] for g in got], ref.loc[idx, "weighted"])
        res["scores"] = [{"row": i, **g} for i, g in zip(idx, got)]
        result["variants"][v] = res
        print(json.dumps({k: x for k, x in res.items() if k != "scores"}, indent=1, default=str), flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1, default=str))


if __name__ == "__main__":
    main()
