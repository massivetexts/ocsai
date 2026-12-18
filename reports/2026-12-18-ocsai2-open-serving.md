# Serving the open Ocsai 2 replacement in OCS at low cost (item 57, 2026-12-18)

Status: Step 1 (merge) and Step 2 (serving prototype, cost model, provider check) are done. **Step 3 (measurements on Modal) has not run.** It waits for Peter's Modal cap, so every throughput and cold-start number below is an estimate until then. Nothing was spent on Modal: only the free volume listing and small file downloads.

## 1. Merge

- `open-sft-speed` (a53a3dd..3a3bc72, 4 commits) is merged into ocsai-py `main` as **merge commit 254f1d1** (`--no-ff`, not pushed).
- It touches `docs/open-weight-training.md`, `ocsai/train/open_sft.py` and `tests/train/test_open_sft_speed.py`. Main's uncommitted edit from another session (`ocsai/inference/chat_scorer.py`) and its untracked files were not touched.
- `tests/train` passed on the branch before the merge: 29 passed.
- This branch (`organisciak/ocsai2-serving`) is fast-forwarded onto it.

## 2. How OCS calls Ocsai today (read only)

- **API backend:** `~/workprojects/ocs/ocs-online/ocs_api.py` (Flask-RESTX), production on `openscoring.du.edu`. `ocs-js-refactor` is the Next.js front end and calls `POST ${API_URL}/llm`.
- **Request shape:** `/llm` takes CSV text in `input` (many rows per request), plus `model`, `task`, `language`, `question`, `prompt` and `logprob_scoring`.
  - The web UI caps an upload at 1,000 rows and posts it **sequentially in chunks of 20 rows** (`src/lib/scoring/llm.ts`, `chunkSize: 20`).
  - API users can send larger batches. The rate limit defaults to 10,000/day and 1,000/hour, and costs one unit per row.
- **Scoring path:**
  - `ocs/api/scorers.py::score_llm_input` sends the rows through ocsai-py's `Chat_Scorer` + `Ocsai2_Prompter`, with `max_async_processes=9` and batches of 10.
  - With `logprob_scoring`, it asks for `top_probs=5`, which is weighted@5 on the GPT model's single "10"–"50" token.
- **Cache:** every (prompt, response, task, language, model) is cached, so a repeat is never re-scored.
  - Production uses `cache_type: redis`. The older Parquet cache is archived in `llmcache-archive-03-2026/`.
  - Usage is also logged per request to the Redis list `api_usage` (last 100,000 requests). That log is on the production server, which was not reachable from here (SSH timed out; likely needs the DU VPN), so it was not read.
- **Production `ocsai2` is the all-data fine-tune** (`ocsai2-all-41m`). The open adapters from run appb-20261217 are **train-split only**: they match the paper models `ocsai2-paper` / `ocsai2-paper-xs`, not the production default.
  - An all-data open run on `cluster_split_all_lg.jsonl` would match production. That is another ~$27 for Gemma, at the appb-20261217 costs.

### Traffic

Source: the Parquet cache archive, de-duplicated across overlapping files. Script: `scripts/serving/ocs_traffic_cost.py`. Output: `reports/serving/ocs_traffic_cost_2025.json`.

- **What a row is:** each row is a response that missed the cache, i.e. one model call. That is the right unit for GPU load; it is not the number of requests.
- **Coverage:** the archive covers 2022-10 to 2026-02-02 and stops there, so 2026 traffic, including the GPT-4.1 `ocsai2` models, is not in it.

| 2025 | |
|---|---|
| model calls (rows) | 2.56 M; mean 213 k/month (min 61 k, max 631 k in Dec 2025) |
| active days | 351 of 365 |
| rows per cache write (≈ per request chunk) | median 10, p99 137 |
| hour of day / weekday | nearly flat across UTC hours; Sat and Sun each ~12% |
| share of rows in Mon–Fri 08:00–18:00 America/Denver | **33%** |

Bursts drive the scale-to-zero cost. The table below joins request times within the idle window.

| idle window | billed warm hours/month | cold starts/month |
|---|---|---|
| 60 s | 53 | 925 |
| 5 min | 77 | 353 |
| 15 min | 117 | 205 |
| 30 min | 160 | 153 |

## 3. The serving prototype

| file | what |
|---|---|
| `ocsai/serving/readout.py` | the eval readout on an inference engine (no vLLM import) |
| `tests/serving/test_readout.py` | 3 tests (pass); full `tests/serving` + `tests/train`: 32 passed |
| `scripts/serving/ocsai2_vllm_modal.py` | Modal app: `merge`, `quantize`, `reference`, the `Scorer` server, warm-pool crons |
| `scripts/serving/bench_serving.py` | Step 3 measurements against the deployed app |
| `scripts/serving/ocs_traffic_cost.py` | traffic and cost model |

### Weighted@5 is not "top-5 logprobs" for the open models

- **The difference:** the GPT-4.1 models write one token ("10"–"50"), so OCS's top-5 token logprobs are weighted@5. The open models write the score as "4.3", which is three tokens. The eval's weighted@5 (`open_sft._summarise`) is the top 5 of the **41 candidates** 1.0–5.0, each scored by teacher forcing. The top 5 of one generated token would only give the integer digit.
- **The server's method:** it runs the eval's factored readout on vLLM. Each response becomes **5 engine requests**: the prompt plus "1." through "5.". From each it gets:
  - log P(I) and log P("." | I) as prompt-token logprobs;
  - log P(T | I.) for the ten digit tokens by token id, using vLLM 0.35's `logprob_token_ids`, so no top-k cut can drop one.
- **Assembly:** the 41 log-probabilities go through the same `_summarise`.
- **Fallback:** a prompt that does not tokenize as prompt + [digit, ".", digit] falls back to the 41 full candidates.
- **Prefix reuse:** the shared prompt prefix is reused through `prompt_logprob_start` and the prefix cache.
- **Tests:** with an engine stand-in that computes vLLM-shaped logprobs from a tiny Gemma 3, the server readout equals `score_examples` to 1e-4 on every column, on both paths.
- **Prompt parity:** checked with the real adapters' tokenizers and chat templates on 300 test rows.
  - Every rendered prompt ends with the `prompt_tail` that training recorded.
  - All 300 take the factored path.
  - There is exactly one BOS, because the server sends token ids, not text.
  - Mean prompt length: Gemma 77 tokens, Qwen 80.
- **Agreement to expect:** row-level identity is not attainable across runtimes. The speedup report (section 4) found weighted@5 moving by up to .35 between sdpa and eager on the same weights, with 92% top-1 agreement. Step 3 therefore reports, on 500 test rows:
  - r and RMSE against the saved test CSV;
  - top-1 agreement;
  - the same against a bf16 transformers reference (`::reference`, the eval's own code on the merged weights), which separates runtime drift from quantization drift.

### What the app does

- **`merge`** (CPU, 8 cores / 64 GiB):
  - loads the base exactly as training did (`open_sft.load_model`, bf16);
  - runs `PeftModel.merge_and_unload`;
  - saves to volume `ocsai2-serving:/<model>/bf16` with the adapter's tokenizer and chat template and `serving_info.json` (`chat_template_kwargs`, `prompt_tail`).
- **Targets:** Gemma 4 12B by default; Qwen 3.5 9B with `--model qwen35_9b`.
- **vLLM support:** vLLM 0.35.0 lists `Gemma4ForCausalLM`/`Gemma4ForConditionalGeneration` (and applies Gemma 4's final-logit soft-cap) and `Qwen3_5ForCausalLM`/`ForConditionalGeneration`.
- **`quantize`** (llm-compressor 0.16, A100-80GB):
  - `fp8`: FP8_DYNAMIC, data-free. It runs as W8A8 on L4/L40S/H100 and as W8A16 on A10/A100.
  - `w4a16`: GPTQ 4-bit, group 128, calibrated on 512 Ocsai 2 train rows (prompt + target).
  - Not quantized: the LM head, the vision/audio towers, and Qwen's 32-wide `in_proj_a/b`.
  - Sizes: 8-bit is ~12 GB for Gemma and ~9 GB for Qwen; 4-bit is ~7 GB and ~6 GB. Both fit an L4 or A10 (24 GB).
  - T4 is not a fit: it has no bf16, and the 4-bit Marlin kernels need Ampere or newer.
- **`Scorer`** (vLLM 0.35.0):
  - scales to zero (`min_containers=0`) with `OCSAI_SCALEDOWN_S`, default 300 s;
  - `max_containers=2` as a spend guard;
  - CPU + **GPU memory snapshots** (`enable_memory_snapshot`, `experimental_options={"enable_gpu_snapshot": True}`, which Modal labels alpha). It loads and warms vLLM, then calls `llm.sleep(level=1)` before the snapshot and `wake_up()` after restore, as in Modal's vLLM snapshot example. `OCSAI_SNAPSHOT=0` deploys a copy without snapshots for the comparison;
  - methods `score`, `ping` (the cheap warm-up), and HTTPS `web_score`/`web_ping` behind Modal proxy auth.
- **Warm pool:** `OCSAI_WARM_CRON="0 8 * * 1-5|0 18 * * 1-5"` adds two cron functions that call `update_autoscaler(min_containers=1/0)`. The timezone is `OCSAI_WARM_TZ`, default America/Denver.
- **Offline check:** the app imports and registers its functions with and without snapshots and with the warm crons. None of it has run on Modal.

## 4. Cost model (Modal list prices, modal.com/pricing, read 2026-12-18)

**Prices:**
- GPU $/s: T4 .000150, L4 .000206, A10 .000275, L40S .000553, A100-40GB .000608, A100-80GB .000747, H100 .001192.
- CPU $.0000131 per core-second; memory $.00000222 per GiB-second.
- The container is assumed to reserve 2 cores and 16 GiB next to the GPU. The snapshot build asks for 32 GiB, which adds $0.13/h.

**Unverified from the pricing page:**
- free monthly credit ($30 Starter / $100 Team);
- multipliers of 1.15–1.75× for region pinning and 3× for non-preemptible. The server does not pin a region and is preemptible.

**Throughput:** the rows/s are **assumptions until Step 3** (the speedup report's transformers readout did ~17 rows/s for Gemma 12B on an H100). Because traffic is small, compute is a minor part of every scenario: 213 k rows/month at 10 rows/s is 6 GPU-hours.

| variant @ GPU | assumed rows/s | $/h (GPU + 2 cores + 16 GiB) | compute $ per 1,000 rows | always on $/mo | Mon–Fri 08–18 warm, scale-to-zero (5 min) outside, $/mo | scale-to-zero, 5 min idle, $/mo | scale-to-zero, 15 min idle, $/mo |
|---|---|---|---|---|---|---|---|
| Gemma 12B bf16 @ H100 | 60 | 4.51 | 0.021 | 3,295 | 1,215 | 354 | 534 |
| Gemma 12B bf16 @ L40S | 20 | 2.21 | 0.031 | 1,615 | 599 | 178 | 266 |
| **Gemma 12B fp8 @ L4** | 10 | **0.96** | 0.027 | 704 | 263 | **80** | 119 |
| Gemma 12B fp8 @ A10 | 8 | 1.21 | 0.042 | 885 | 332 | 103 | 151 |
| Gemma 12B w4a16 @ L4 | 10 | 0.96 | 0.027 | 704 | 263 | 80 | 119 |
| Qwen 9B bf16 @ L4 (tight: ~19 GB weights) | 10 | 0.96 | 0.027 | 704 | 263 | 80 | 119 |
| Qwen 9B fp8 @ L4 | 12 | 0.96 | 0.022 | 704 | 262 | 79 | 118 |

**How each column is computed:**
- Scale-to-zero = billed warm hours from the 2025 request times for that idle window, plus 60 s billed per cold start, plus busy time.
- The working-hours column is 217 warm hours a month, plus scale-to-zero for the 67% of rows that fall outside them.
- The months vary from 61 k to 631 k rows, but the scale-to-zero cost follows the number of bursts more than the number of rows.

**Readings:**
- Scale-to-zero on an L4 with an 8-bit model costs about **$80/month at a 5-minute idle window**, or $50–60 at 60 s. The catch is ~350 cold starts a month (~900 at 60 s), and each one makes the first chunk of a user's upload wait.
- A weekday working-hours warm pool costs 3× more and still leaves two thirds of the traffic on cold starts. OCS users are spread across time zones and weekends.
- The cheaper way to hide cold starts is to have OCS call `ping` when someone opens the LLM scoring page, and to keep the snapshot restore fast.

## 5. Serverless per-token LoRA hosting

Checked 2026-12-18; no accounts were created. **No provider serves a custom LoRA on Gemma 4 12B or Qwen 3.5 9B per token:**

- **Fireworks:** "Specialized Model Inference" takes a PEFT folder (rank ≤ 64) with no idle charge, but only on GLM 5.3 Flash, Kimi K3 and Muse Glimmer 30B. "Adapters trained on any other base model can't be loaded onto serverless." Other bases need a dedicated deployment (H100 $8/GPU-h).
- **Together:** "Serverless LoRA inference (including Serverless Multi-LoRA) has been discontinued."
  - Qwen 3.5 9B multi-LoRA is dedicated only, on 4× H100 (H100 $5.49/GPU-h). It does accept our target modules (`in_proj_qkv/z/a/b`, `out_proj`) at rank ≤ 64.
  - Gemma 4 12B is not listed.
  - The base Qwen 3.5 9B is serverless at $0.17/$0.25 per M tokens, with top_logprobs ≤ 20; prompt logprobs are not documented.
- **DeepInfra:** no PEFT LoRA upload for LLMs (its LoRA API takes Civitai sources). Custom models bill per GPU-hour.
- **Baseten:** no adapter hosting. Dedicated L4 is $1.70/h.

Even where serverless LoRA exists, OpenAI-style APIs return at most top-20 logprobs at generated positions and usually no prompt logprobs. That is not enough for the 41-candidate readout. It would need five calls per response, each with `echo` prompt logprobs plus logprobs for the ten digit tokens (≈ 100 tokens × 5 per response). Self-hosting on Modal is the only route found with no idle cost beyond the scale-to-zero window.

## 6. Step 3 plan and estimate

| step | GPU | est. |
|---|---|---|
| image builds (vLLM, llm-compressor, trainer pins) | CPU | ~$0.5 |
| `merge` Gemma + Qwen | CPU 8c/64 GiB, ~20 min each | ~$0.6 |
| `quantize` fp8 + w4a16 for Gemma (and fp8 for Qwen) | A100-80GB, ~1.5 h total | ~$5 |
| `reference` 500 rows, both models | A100-80GB, ~10 min each | ~$1 |
| deploy + bench: Gemma fp8 and w4a16 on L4 (snapshot and no-snapshot), Gemma bf16 on L40S, Qwen fp8 on L4 | ~3 h container time | ~$4 |
| retries / debugging margin (first runs of llm-compressor on Gemma 4 and of vLLM GPU snapshots are the risks) | | ~$8 |
| **total** | | **~$20; suggested cap $25** |

Measurements to fill in:
- cold start with and without snapshot (3 each);
- warm latency for one response;
- 1,000 rows in one call and as OCS sends them (50 × 20);
- agreement on 500 rows, quantized vs bf16 vs the saved CSV (r, RMSE, top-1).

All apps are stopped afterwards (`modal app stop ocsai2-serve` and `ocsai2-serve-nosnap`).

## 7. Recommendation (provisional, pending Step 3)

1. **Serve Gemma 4 12B, 8-bit (fp8), on one L4, scaled to zero with a 5-minute idle window and GPU snapshots:** about $80/month at 2025 volumes, plus ~$0.03 per 1,000 responses of compute. Add a `ping` from OCS's scoring page, so most users never see a cold start. Keep the w4a16 copy if fp8 does not fit with the snapshot memory, or if Step 3 shows L4 throughput is short.
2. **Keep Qwen 3.5 9B as the fallback**: r .802 vs Gemma's .816. It fits an L4 even in bf16.
3. **Before switching OCS's default `ocsai2`, train the all-data open model**: the current adapters reproduce `ocsai2-paper`, not production's all-data `ocsai2`. It must be served by 2027-01-14.
4. **Skip the working-hours warm pool** unless cold starts measure badly. It triples the bill and covers only a third of the traffic.
5. **Integration (not done; OCS was read only):** add an ocsai-py interface that POSTs `{"rows": [{"system", "user"}]}` (the `Ocsai2_Prompter` output) to `web_score`, and maps `weighted5 × 10` / `top × 10` to Ocsai 2's 10–50 scale. OCS's existing cache then stops repeats from reaching the GPU.
