# Serving the open Ocsai 2 replacement in OCS at low cost (item 57, 2026-12-18)

Status: all three steps are done. Step 3 ran on Modal on 2026-12-18 under Peter's cap ($25, later raised to $40); spend is in section 6 and is provisional, because Modal's billing lags. Every app started for it is stopped. The cost table in section 4 uses the measured throughput and cold starts. The merge, quantization, reference, `score`/`ping` and the warm-pool crons were exercised on Modal. **The HTTPS endpoints `web_score`/`web_ping` were never called** (they need Modal proxy-auth tokens), so they are untested.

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
- **Prefix reuse:** the requests ask vLLM to reuse the shared prompt prefix (`prompt_logprob_start`, prefix cache). Measured in Step 3, this did not save work: each of the five requests still prefills the prompt (section 6).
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
  - Measured sizes on the volume: Gemma fp8 15.0 GB and w4a16 9.75 GB; Qwen fp8 11.0 GB (Qwen w4a16 was not made). Both fit an L4 or A10 (24 GB); the unquantized embeddings and vision tower keep the files above the weight-only estimate.
  - T4 is not a fit: it has no bf16, and the 4-bit Marlin kernels need Ampere or newer.
- **`Scorer`** (vLLM 0.35.0):
  - scales to zero (`min_containers=0`) with `OCSAI_SCALEDOWN_S`, default 300 s;
  - `max_containers=2` as a spend guard;
  - CPU + **GPU memory snapshots** (`enable_memory_snapshot`, `experimental_options={"enable_gpu_snapshot": True}`, which Modal labels alpha). It loads and warms vLLM, then calls `llm.sleep(level=1)` before the snapshot and `wake_up()` after restore, as in Modal's vLLM snapshot example. `OCSAI_SNAPSHOT=0` deploys a copy without snapshots for the comparison;
  - methods `score`, `ping` (the cheap warm-up), and HTTPS `web_score`/`web_ping` behind Modal proxy auth (the HTTPS pair is untested).
- **Warm pool:** `OCSAI_WARM_CRON="0 8 * * 1-5|0 18 * * 1-5"` adds two cron functions that call `update_autoscaler(min_containers=1/0)`. The timezone is `OCSAI_WARM_TZ`, default America/Denver.
- **Fixes made during Step 3:**
  - the script now finds its repo path only when run locally;
  - deploy settings reach the container through `env`, because the container re-imports the script without the deploy shell's variables;
  - FlashInfer's sampler is off (`VLLM_USE_FLASHINFER_SAMPLER=0`): its JIT build cost minutes on every fresh container, and a temperature-0, one-token readout does not need it;
  - GPTQ gets the tokenizer as `processor`;
  - `ping` reports `engine_age_s`, which shows whether a container was restored from a snapshot or loaded fresh;
  - `OCSAI_MEMORY_MB` sets the container memory;
  - `profile_engine` is a diagnostic.

## 4. Cost model (Modal list prices, modal.com/pricing, read 2026-12-18)

**Prices:**
- GPU $/s: T4 .000150, L4 .000206, A10 .000275, L40S .000553, A100-40GB .000608, A100-80GB .000747, H100 .001192.
- CPU $.0000131 per core-second; memory $.00000222 per GiB-second.
- The container is assumed to reserve 2 cores and 16 GiB next to the GPU. The snapshot build asks for 32 GiB, which adds $0.13/h.

**Unverified from the pricing page:**
- free monthly credit ($30 Starter / $100 Team);
- multipliers of 1.15–1.75× for region pinning and 3× for non-preemptible. The server does not pin a region and is preemptible.

**Throughput and cold starts are measured** (section 6). Each cold start is billed at 110 s, the typical fresh load. The container is billed for 2 cores and 16 GiB: the recommended deploy has no snapshot, and a snapshot deploy adds $0.13/h for 32 GiB. Traffic is small, so compute stays a minor part of every scenario: 213 k rows/month at 6.85 rows/s is 8.6 GPU-hours.

| variant @ GPU | measured rows/s | $/h (GPU + 2 cores + 16 GiB) | compute $ per 1,000 rows | always on $/mo | Mon–Fri 08–18 warm, scale-to-zero (5 min) outside, $/mo | scale-to-zero, 5 min idle, $/mo | scale-to-zero, 15 min idle, $/mo |
|---|---|---|---|---|---|---|---|
| **Gemma 12B fp8 @ L4** | 6.85 | **0.96** | 0.039 | 704 | 268 | **88** | 124 |
| Gemma 12B w4a16 @ L4 | 4.70 | 0.96 | 0.057 | 704 | 270 | 91 | 128 |
| Gemma 12B bf16 @ L40S | 18.3 | 2.21 | 0.034 | 1,615 | 606 | 189 | 273 |
| Qwen 9B fp8 @ L4 | 8.79 | 0.96 | 0.030 | 704 | 266 | 86 | 122 |

Scale-to-zero on the 2025 request times: a 60 s idle window gives 66 billed hours and 924 cold starts a month; 5 min gives 82 h and 353; 15 min gives 120 h and 204; 30 min gives 163 h and 153. Data: `reports/serving/ocs_traffic_cost_2025_measured.json`; the first estimate, made before Step 3, is in `ocs_traffic_cost_2025.json`.

**How each column is computed:**
- Scale-to-zero = billed warm hours from the 2025 request times for that idle window, plus 110 s billed per cold start, plus busy time.
- The working-hours column is 217 warm hours a month, plus scale-to-zero for the 67% of rows that fall outside them.
- The months vary from 61 k to 631 k rows, but the scale-to-zero cost follows the number of bursts more than the number of rows.

**Readings:**
- Scale-to-zero on an L4 with the 8-bit Gemma costs about **$88/month at a 5-minute idle window**, plus about 4 cents per 1,000 responses. The catch is ~350 cold starts a month, each about 2 minutes (section 6), which the first chunk of a user's upload waits for.
- A weekday working-hours warm pool costs 3× more and still leaves two thirds of the traffic on cold starts. OCS users are spread across time zones and weekends.
- Bf16 on an L40S is 2.7× faster and agrees best with the eval, at 2.1× the monthly cost.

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

## 6. Step 3 measurements (Modal, 2026-12-18)

Raw results are in `reports/serving/`: `bench_*.json` (per-row scores, cold starts, latencies), `reference_*_n500.json` (the transformers reference) and `profile_engine_gemma4_fp8_L4.jsonl`.

**Agreement.** On the same 500 test rows (seed 0), weighted@5 on the 1–5 scale was compared three ways:
- against the saved paper eval CSV;
- against a bf16 transformers reference, the eval's own code on the merged weights (`::reference`);
- against the human targets.

| | vs saved eval: r / RMSE / max abs | top-1 = saved | vs bf16 transformers reference: r / RMSE | vs human targets: r / RMSE (saved eval on the same rows) |
|---|---|---|---|---|
| Gemma merged, transformers bf16 (`::reference`) | .9998 / .016 / .17 | 97.6% | – | .841 / .456 (.842 / .455) |
| Gemma bf16, vLLM, L40S | .9986 / .037 / .24 | 93.6% | .9989 / .034 | .842 / .455 |
| **Gemma fp8, vLLM, L4** | **.9977 / .048 / .44** | 90.6% | .9977 / .048 | **.843 / .453** |
| Gemma w4a16, vLLM, L4 | .9963 / .061 / .33 | 86.4% | .9963 / .061 | .842 / .454 |
| Qwen merged, transformers bf16 (`::reference`) | .9988 / .034 / .24 | 96.4% | – | .827 / .470 |
| Qwen fp8, vLLM, L4 | .9983 / .039 / .29 | 93.6% | .9986 / .037 | .825 / .472 (.826 / .471) |

- **The merge is exact:** the transformers reference reproduces the paper's scores at r .9998.
- **Neither vLLM nor quantization changes accuracy against the human scores.** Every served variant is within .002 r of the saved eval on the same rows: fp8 Gemma is +.0016, the others within ±.001.
- **Row-level drift is the expected size.** It is the near-tie flip described in the speedup report, section 4: a candidate moving in or out of the top five.
- **Batch composition alone moves single rows too:** up to .27 in weighted@5 for the same fp8 model on the same rows.
- **Readout path:** all 500 rows took the factored readout.

**Speed** (1,000 test rows, seed 1):

| | warm, one response (median of 10) | 1,000 rows in one call | 1,000 rows as OCS sends them (50 × 20, sequential) |
|---|---|---|---|
| Gemma fp8, L4 | 0.37 s | 146 s (6.85 rows/s) | 156 s |
| Gemma w4a16, L4 | 0.38 s | 213 s (4.70 rows/s) | 223 s |
| Gemma bf16, L40S | 0.19 s | 55 s (18.3 rows/s) | 62 s |
| Qwen fp8, L4 | 0.29 s | 114 s (8.79 rows/s) | 121 s |

**Where the time goes** (`profile_engine`, Gemma fp8, L4, 1,000 rows):
- the full readout took 152 s;
- the same 5,000 requests without prompt logprobs took 129 s;
- 1,000 plain one-token prompts took 25 s.

So the cost is prefill: each response's five requests recompute the ~80-token prompt. The prefix cache did not help in vLLM 0.35. Running each prompt once first ("warm prefix"), globally or in chunks of 64 or 128 rows, was slower: 180–184 s against 153–158 s. That is why it is off. 8 CPU cores instead of 2 changed nothing. A readout that prefilled each prompt once would be up to ~5× faster; that is the next optimisation, if large files matter.

**Cold starts.** These are end-to-end ping times after the container had scaled to zero: Modal scheduling plus load plus restore.

| | cold starts (s) | of which restored from a GPU snapshot |
|---|---|---|
| Gemma fp8, L4, snapshot deploy (2 deploys, 11 cold starts) | 14.7, 22.5; the others 105–196, median 114 | 2 of 11 |
| Gemma fp8, L4, snapshot deploy with 64 GiB | 103–136, median 106 | 0 of 8 (all loaded fresh: `engine_age_s` ≈ 5.5) |
| Gemma fp8, L4, **no snapshot** (n = 3, still falling) | 225 (first: compile caches empty), 127, 93 | – |
| Gemma w4a16, L4, snapshot | 220, 15.1, 156, 104, 103 | 1 of 5 |
| Gemma bf16, L40S, snapshot (48 GiB) | 144, 89, 95, 69, 55 | 0 of 5 |
| Qwen fp8, L4, snapshot | 284, 242, 13.0, 271, 246 | 1 of 5 |

- **GPU snapshot restores are fast but rare.** Modal's GPU snapshots (alpha) restored in **13–23 s**, but only 4 times in 34 cold starts on snapshot deploys. Every other start loaded vLLM from the volume (~70 s of engine load) on top of scheduling.
- **The restore failures:** one restore failed with exit code 137 and Modal fell back to "no snapshots". Raising memory to 64 GiB did not help; that run created new snapshots on every start and restored none.
- **Without snapshots**, a Gemma fp8 cold start settles at about **1.5–2 minutes** once the torch-compile cache on the volume is warm. The very first start of a new image is longer.
- **Qwen 3.5's 4-minute starts are not a clean number.** They come only from a snapshot deploy, which logged a failed restore (exit 137) and a retry without snapshots. No no-snapshot Qwen deploy was measured.
- **How restores were identified:** the bench JSONs record `"from_snapshot": true` for every start on a snapshot deploy, so that field means nothing. Restores were told apart by wall time and, in the 64 GiB run, by `engine_age_s`.
- **4 of 34 is the hit rate just after fresh deploys:** 5–8 starts each, three variants on one app, four benchmarks at once. Modal says a function needs several starts per GPU type before its snapshots cover it, so the steady-state hit rate is unknown.
- **The 110 s boot charge in section 4 rests on few samples:** n = 3 no-snapshot starts (still falling) plus the fresh loads on snapshot deploys.
- **Warm pool, tested:** a deploy with `OCSAI_WARM_CRON` and a 10 s idle window, with `warm_on` called by hand, started a Scorer container with no request. A ping about 100 s later hit it as it finished loading (`start_seconds` 104). After `warm_off`, the containers drained to zero within about 2 minutes. The app (`ocsai2-serve-crontest`) is stopped.
- **Before the FlashInfer fix**, the first container took 373 s.

**Spend** (Modal billing for apps named `ocsai2-serve*`, 2026-12-18), **provisional:**
- **$4.37 posted**, through the 15:00 UTC hour, which looks partial;
- **upper bound about $9** once the last hours post: up to four benchmarks ran in parallel 15:00–16:00 (three L4 apps and one L40S), then the 64 GiB cold-start test and the cron test until about 16:30 UTC.

Either way it is well under the $25 cap. Each app started for Step 3 was stopped afterwards: `ocsai2-serve`, `-nosnap`, `-l40s`, `-mem64`, `-crontest`, and the ephemeral merge, quantize, reference and profile runs. The volumes `ocsai2-serving` (merged and quantized weights, ~78 GB: about $7/month at $0.09/GiB, or nothing if the 1 TiB/month free allowance on the pricing page applies; unverified) and `ocsai2-serving-cache` (HF and compile caches) remain. `ocsai2-open-ladder` was only read.

## 7. Recommendation

1. **Serve Gemma 4 12B fp8 on one L4, scaled to zero, without GPU snapshots for now:**
   - deploy with `OCSAI_VARIANT=gemma4_12b/fp8 OCSAI_GPU=L4 OCSAI_SNAPSHOT=0 OCSAI_SCALEDOWN_S=300`;
   - cost: about **$88/month** at 2025 volumes, plus ~4 cents per 1,000 responses;
   - quality: same as the paper eval against human scores (r .843 vs .842 on 500 rows);
   - why no snapshots: restores worked 4 times in 34, so they mostly add memory cost. Turn them on again (`OCSAI_SNAPSHOT=1`) once Modal's GPU snapshots leave alpha; a restore is 13–23 s.
2. **Hide the ~2-minute cold start.**
   - OCS should call `web_ping` when someone opens the LLM scoring page or picks the model. By the time a file is chosen and parsed, the container is usually up. (`ping` was tested through the Modal client; the HTTPS route is not tested.)
   - One container serves one request at a time: a second user scoring at the same moment starts a second cold container (`max_containers=2`), and a third waits. The cost model assumes one container.
   - A 15-minute idle window instead of 5 costs ~$36/month more and cuts cold starts from ~350 to ~200 a month.
   - Skip the working-hours warm pool: it triples the bill and covers only a third of the traffic.
3. **If large files feel slow, use bf16 on an L40S instead.** It is 2.7× faster (1,000 rows in about a minute instead of 2.5), agrees best with the eval, and costs about $189/month.
   - The cheaper fix is a one-prefill readout (section 6), which should bring the L4 close to that speed.
   - w4a16 saves nothing on an L4 and is slower and slightly less faithful, so skip it.
4. **Keep Qwen 3.5 9B fp8 as the fallback:** pooled r .802 against Gemma's .816. It is slightly faster on an L4. Its cold starts were 4–5 minutes on a snapshot deploy with a failed restore; a no-snapshot Qwen start was not measured.
5. **Before switching OCS's default `ocsai2`, serve the all-data Gemma run.**
   - The current adapters reproduce `ocsai2-paper`, not production's all-data `ocsai2`.
   - The all-data run started in parallel on its own volume path. When it finishes: `modal run scripts/serving/ocsai2_vllm_modal.py::merge` and `::quantize --scheme fp8` with a new `MODELS` entry for its adapter path, then deploy.
   - It must be live before 2027-01-14.
6. **Integration (not done; OCS was read only):**
   - add an ocsai-py interface that POSTs `{"rows": [{"system", "user"}]}` (the `Ocsai2_Prompter` output) to `web_score`, with Modal proxy-auth headers;
   - map `weighted5 × 10` / `top × 10` to Ocsai 2's 10–50 scale;
   - OCS's existing cache then stops repeats from reaching the GPU.
