"""OCS scoring traffic, from the cache archive, and a Modal cost model for serving the open
Ocsai 2 models.

Read-only: it reads OCS's Parquet response caches (every row is one scored response that missed
the cache, i.e. one model call) and prints JSON. Nothing is written to OCS.

    uv run --no-project --with pandas --with pyarrow python scripts/serving/ocs_traffic_cost.py \
        --cache-root ~/workprojects/ocs/ocs-online --year 2025 [--rows-per-s gemma4_12b_fp8@L4=20 ...]

Caveats: the local archive ends in early Feb 2026 (production moved its cache to Redis; the
`api_usage` Redis list on the server was not reachable). The cache keeps the first time a
(prompt, response, task, language, model) was scored, so repeats are not counted: this is GPU
load, not request count. Several archive files overlap, so rows are de-duplicated on the key
plus timestamp.
"""

from __future__ import annotations

import argparse
import glob
import json
import os

# Modal list prices, https://modal.com/pricing, read 2026-12-18 ($ per second).
GPU_PER_S = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553,
             "A100-40GB": 0.000608, "A100-80GB": 0.000747, "H100": 0.001192}
CPU_CORE_PER_S = 0.0000131      # physical core (2 vCPU)
MEM_GIB_PER_S = 0.00000222
# What the serving container is assumed to reserve next to its GPU.
CPU_CORES, MEM_GIB = 2, 16
HOURS_PER_MONTH = 730.0

# Which model variant fits which GPU (weights in GB; vLLM needs a few GB more for activations and
# KV cache, which is small here: ~100-token prompts).
FITS = {
    "bf16":   {"gemma4_12b": ["L40S", "A100-40GB", "A100-80GB", "H100"],
               "qwen35_9b": ["L4*", "A10*", "L40S", "A100-40GB", "A100-80GB", "H100"]},
    "fp8":    {"gemma4_12b": ["L4", "A10", "L40S", "A100-40GB", "H100"],
               "qwen35_9b": ["L4", "A10", "L40S", "A100-40GB", "H100"]},
    "w4a16":  {"gemma4_12b": ["T4?", "L4", "A10", "L40S"],
               "qwen35_9b": ["T4?", "L4", "A10", "L40S"]},
}


def hourly(gpu: str, mem_gib: float = MEM_GIB) -> float:
    return 3600 * (GPU_PER_S[gpu] + CPU_CORES * CPU_CORE_PER_S + mem_gib * MEM_GIB_PER_S)


def load_cache(root: str):
    import pandas as pd
    files = (glob.glob(os.path.join(root, "llmcache-archive-*", "**", "*.parquet"), recursive=True)
             + glob.glob(os.path.join(root, "data", "llmcache", "**", "*.parquet"), recursive=True))
    cols = ["prompt", "response", "type", "language", "model", "timestamp"]
    parts = []
    for f in files:
        d = pd.read_parquet(f)
        parts.append(d[[c for c in cols if c in d.columns]])
    df = pd.concat(parts).drop_duplicates([c for c in cols])
    df["dt"] = pd.to_datetime(df["timestamp"], unit="s", utc=True)
    return df


def warm_seconds(ts, window_s: float, boot_s: float) -> tuple[float, int]:
    """Billed container seconds under scale-to-zero: the union of [t, t + window] over request
    times, plus `boot_s` per cold start (a gap longer than the window). Busy time inside a
    request is ignored here (it is added separately from throughput)."""
    ts = sorted(ts)
    total, starts = 0.0, 0
    cur_start = cur_end = None
    for t in ts:
        if cur_end is None or t > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end, starts = t, t + window_s, starts + 1
        else:
            cur_end = t + window_s
    if cur_end is not None:
        total += cur_end - cur_start
    return total + starts * boot_s, starts


def in_working_hours(dt_utc, tz: str, start_h: int, end_h: int):
    local = dt_utc.dt.tz_convert(tz)
    return (local.dt.dayofweek < 5) & (local.dt.hour >= start_h) & (local.dt.hour < end_h)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-root", default=os.path.expanduser("~/workprojects/ocs/ocs-online"))
    ap.add_argument("--year", default="2025")
    ap.add_argument("--tz", default="America/Denver")
    ap.add_argument("--work-start", type=int, default=8)
    ap.add_argument("--work-end", type=int, default=18)
    ap.add_argument("--boot-s", type=float, default=60.0, help="billed seconds per cold start")
    ap.add_argument("--rows-per-s", action="append", default=[],
                    help="variant@GPU=rows_per_second (measured); replaces the default estimates")
    ap.add_argument("--mem-gib", type=float, default=MEM_GIB, help="container memory reserved next to the GPU")
    args = ap.parse_args()

    df = load_cache(args.cache_root)
    yr = df[df["dt"].dt.year == int(args.year)]
    months = yr.groupby(yr["dt"].dt.month).size()
    ts = (yr["timestamp"]).tolist()
    n = len(yr)
    out = {"source": "OCS Parquet response cache (cache misses = model calls)",
           "span": [str(df["dt"].min()), str(df["dt"].max())],
           "year": args.year, "rows": int(n), "rows_per_month_mean": n / 12,
           "rows_per_month_max": int(months.max()), "rows_per_month_min": int(months.min()),
           "active_days": int(yr["dt"].dt.date.nunique()),
           "rows_per_month_by_month": {int(k): int(v) for k, v in months.items()}}
    wk = in_working_hours(yr["dt"], args.tz, args.work_start, args.work_end)
    out["working_hours"] = {"tz": args.tz, "hours": f"Mon-Fri {args.work_start}:00-{args.work_end}:00",
                            "share_of_rows": float(wk.mean()),
                            "warm_hours_per_month": 5 * (args.work_end - args.work_start) * 52 / 12}
    sz = {}
    for w in (60, 300, 900, 1800):
        secs, starts = warm_seconds(ts, w, args.boot_s)
        secs_off, starts_off = warm_seconds(yr.loc[~wk, "timestamp"].tolist(), w, args.boot_s)
        sz[w] = {"warm_h_per_month": secs / 3600 / 12, "cold_starts_per_month": starts / 12,
                 "outside_work_warm_h_per_month": secs_off / 3600 / 12,
                 "outside_work_cold_starts_per_month": starts_off / 12}
    out["scale_to_zero"] = sz

    # Throughput: measured values override these placeholders (rows per second, warm, batched).
    rps = {"gemma4_12b_bf16@H100": 60.0, "gemma4_12b_bf16@L40S": 20.0,
           "gemma4_12b_fp8@L4": 10.0, "gemma4_12b_fp8@A10": 8.0, "gemma4_12b_w4a16@L4": 10.0,
           "qwen35_9b_bf16@L4": 10.0, "qwen35_9b_fp8@L4": 12.0}
    measured = set()
    if args.rows_per_s:
        rps = {}
    for s in args.rows_per_s:
        k, v = s.split("=")
        rps[k] = float(v)
        measured.add(k)

    month_rows = out["rows_per_month_mean"]
    peak_rows = out["rows_per_month_max"]
    work_h = out["working_hours"]["warm_hours_per_month"]
    table = []
    for key, r in rps.items():
        gpu = key.split("@")[1]
        h = hourly(gpu, args.mem_gib)
        busy_h = month_rows / r / 3600
        row = {"variant@gpu": key, "rows_per_s": r, "rows_per_s_measured": key in measured,
               "container_$_per_h": round(h, 3),
               "per_1000_rows_$": round(1000 / r / 3600 * h, 4),
               "busy_h_per_month_mean": round(busy_h, 2),
               "busy_h_per_month_peak": round(peak_rows / r / 3600, 2),
               "always_on_$_per_month": round(HOURS_PER_MONTH * h, 0)}
        for w in (300, 900):
            s = sz[w]
            row[f"scale_to_zero_w{w}_$_per_month"] = round((s["warm_h_per_month"] + busy_h) * h, 1)
            row[f"workhours_warm+stz_w{w}_$_per_month"] = round(
                (work_h + s["outside_work_warm_h_per_month"] + busy_h * (1 - out["working_hours"]["share_of_rows"]))
                * h, 1)
        table.append(row)
    out["cost_table"] = table
    out["assumptions"] = {"gpu_per_s": GPU_PER_S, "cpu_cores": CPU_CORES, "mem_gib": args.mem_gib,
                          "cpu_core_per_s": CPU_CORE_PER_S, "mem_gib_per_s": MEM_GIB_PER_S,
                          "boot_s_billed_per_cold_start": args.boot_s,
                          "prices_read": "https://modal.com/pricing on 2026-12-18"}
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
