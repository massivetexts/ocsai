# Ocsai 2 open models: private Hugging Face release and the self-host kit (2026-12-24)

> **Update, 2026-12-25: the eight repositories are now public** (not gated, Apache 2.0), after a
> load test that all four merged models passed. See section 11. Sections 1 to 10 are the report
> as written on 2026-12-24, when everything was private.

Task: put every reported open Ocsai 2 model on Hugging Face (private first), and finish the
self-hosting guide in pull request 5, with a section for people who need real-time scoring.

**In short**

- Eight private repositories under `massivetexts`: an adapter repository and a merged fp8
  repository for each of the 31B, the two 12B models and Qwen 3.5 9B. Nothing is public.
  All uploads finished and were verified by hash (section 2).
- Every artifact was matched to the run behind its saved scores (section 1). The collapsed
  all-data checkpoint was found and left alone; it was not uploaded.
- Licences: Gemma 4 and Qwen 3.5 are both Apache 2.0. Nothing extra is required of an adapter or
  a merged copy beyond the licence text, attribution and a statement of changes (section 4).
- Pull request 5 now has the repository ids, measured 31B speed, the real-time section, corrected
  prices and the idle cost (section 6).
- The $0.15 a day per serving app is the `reconcile` cron (section 7) A 2-second idle window on it
  was tested on a separate app and cuts that to about $0.05; the live apps are not redeployed.
- Paid compute: none. Possible Modal egress for the volume downloads: see section 9.

## 1. Inventory

Volumes are Modal volumes. Sizes are the weight files. "Scores" are in ocsai-py `data/results/`.

| Model | Adapter (volume `ocsai2-open-ladder`) | Adapter SHA-256 (`adapter_model.safetensors`) | Merged copies (volume `ocsai2-serving`) | Saved scores from it |
|---|---|---|---|---|
| **Gemma 4 31B, paper split** (the paper's headline model) | `/appb-g31-20261218/gemma4_31b_lora64/out/model-best`, step 9,500, 1.96 GB | `fc0c463a031b1c664d1720a386ec80655352ca9c105a6e7b9505e0654c1acf46` | `/gemma4_31b/fp8` (36.1 GB, two files), `/gemma4_31b/bf16` (62 GB) | `ocsai2_lg_gemma4_31b_lora64_eval_weighted5.csv` (+ `_dual_`, `_fullnames_`, `_nolang_`); `open-ladder/appb-g31-20261218/gemma4_31b_lora64/` including `score-only/` |
| **Gemma 4 12B, paper split** (site: `ocsai2-12B-paper`) | `/appb-20261217/gemma4_12b_lora64/out/model-best`, step 9,500, 1.05 GB | `6ba9159e3475ff2c07e3c17779500add8d1de2dab7ea59f6fb38b488a6f71931` | `/gemma4_12b/fp8` (15.0 GB), `/bf16` (23.9 GB), `/w4a16` (9.8 GB) | `ocsai2_lg_gemma4_12b_lora64_eval_weighted5.csv` (+ `_dual_`); `open-ladder/appb-20261217/gemma4_12b_lora64/` |
| **Gemma 4 12B, all data** (site: `ocsai2-12B`), lr 3e-5 | `/all-g12b-lr3e5-20261218/gemma4_12b_lora64_all/out/model`, final step 10,674, 1.05 GB (plus a local copy on the Mac Mini) | `52b0ec270026c35de6faa7ff527c6e8595e26f5ffc7607f9d8ac866fc009ad09` | `/gemma4_12b_all/fp8` (15.0 GB), `/bf16` (23.9 GB) | `ocsai2_lg_gemma4_12b_lora64_all_insample_eval_weighted5.csv` (in-sample only); `open-ladder/all-g12b-lr3e5-20261218/`; `g12_vs_production_gpt_20261221.json` |
| **Qwen 3.5 9B, paper split** | `/appb-20261217/qwen35_9b_lora64/out/model-best`, step 8,000, 0.69 GB | `b0b81810b4c2173e5394b7cafa4f607914d91d092a53f213d3e68f640b8c5a9a` | `/qwen35_9b/fp8` (11.0 GB), `/bf16` (17.9 GB) | `ocsai2_lg_qwen35_9b_lora64_eval_weighted5.csv` (+ `_dual_`); `open-ladder/appb-20261217/qwen35_9b_lora64/` |

**How each artifact was matched to its scores**

- **Adapters.** Each eval metadata file (`*_eval_weighted5.metadata.json`) records the `model_id`
  it scored and `scored_with`. They name exactly the folders above: `model-best` at step 9,500
  (31B and 12B paper), `model-best` at step 8,000 (Qwen), and the final `model` at step 10,674 (12B
  all data). `best.json` inside each `model-best` folder gives the same step and validation loss
  as `run_summary.json`. I downloaded all four and hashed them.
- **Sizes cannot tell them apart, hashes can.** Each run's `model` (final) and `model-best` are
  the same size, and so are the two 12B adapters. The six hashes are all different. Final-step
  adapters, not uploaded: 31B `74538c03...`, 12B paper `8502898a...`.
- **Local copy of the all-data 12B** has the same SHA-256 as the copy on Modal.
- **Merged copies.** A merged file cannot be hashed back to an adapter. The link is
  `serving_info.json` inside each merged folder, written by the merge job, which records the
  adapter path and step: all four name the adapters above. The parity checks then tie the merged
  weights to the saved scores: 12B paper fp8 r .998 with the saved eval on 500 rows (12/18 report),
  12B all fp8 r .998 with its bf16 reference (`parity_gemma4_12b_all_fp8_n500_seed0.json`), 31B fp8
  r .840 against human targets on its sample where bf16 gives .840 (12/19 report), Qwen fp8 r .998.
- **The two 12B fp8 files are the same size** (15,037,393,456 bytes). Their hashes differ
  (section 2), so the repositories do not hold the same model twice.

**The collapsed all-data checkpoint (lr 5e-5).** It is at
`ocsai2-open-ladder:/all-g12b-20261218/gemma4_12b_lora64_all/out/checkpoints/checkpoint-7500`.
That run has no `out/model` folder and no eval. It was not downloaded, uploaded or deleted. Note
that the learning rate alone does not mark it: the good paper-split 12B also used 5e-5. The
folder name `all-g12b-20261218` (no `lr3e5`) is what identifies it. No merged copy of it exists:
`/gemma4_12b_all/` records the lr 3e-5 adapter in `serving_info.json`.

**Other models the paper reports a number for (listed, not uploaded)**

| Model | Where | Scores |
|---|---|---|
| Gemma 3 270M, full fine-tune (Appendix B) | volume `ocsai2-gemma3-artifacts` (`ocsai2-gemma3-270m-main-xdoty-20260325-174717`) | `ocsai2_lg_gemma270m_xdoty_eval_weighted5.csv` |
| Encoders: multilingual-e5-small, multilingual MiniLM-L12, mT5-small encoder (Appendix B) | not located in this pass | paper repo `figures/open_models_metrics.csv` |
| Study 1 ablation, Gemma 4 E4B, five arms A, B, C, C1, D (one seed) | volume `ocsai2-study1-ablation:/s1abl-1/` | `study1_ablation/s1abl-1/` |
| Ensemble-distillation arms, Gemma 4 E2B (12/20 report, not in the paper's tables) | volume `ocsai2-ensemble-distill:/s2/` | report `2026-12-19-ocsai2-ensemble-test.md` |
| Gemma 4 12B w4a16 (4-bit) copy of the paper-split model | `ocsai2-serving:/gemma4_12b/w4a16` | serving benchmarks only |

## 2. Hugging Face repositories (all private, org `massivetexts`)

| Repository | Contents | Size | Weight files and SHA-256 (as stored by Hugging Face) | Verified |
|---|---|---|---|---|
| `massivetexts/ocsai2-12B` | merged fp8 of the all-data 12B (from `/gemma4_12b_all/fp8`) | 15.07 GB, 13 files | `model.safetensors` `bb9b1ab802d6d3074febdb60f48ced1c1b5ded5f01db608c8d0a8bb3de31cdba` | yes |
| `massivetexts/ocsai2-12B-lora` | adapter, lr 3e-5 run, step 10,674 | 1.08 GB, 9 files | `adapter_model.safetensors` `52b0ec27...fc009ad09`: equal to Step 0 | yes |
| `massivetexts/ocsai2-12B-paper` | merged fp8 of the paper-split 12B (from `/gemma4_12b/fp8`) | 15.07 GB, 13 files | `model.safetensors` `d4fd7bbf04d4dcba74a21886e2d6b16a863146f0ab4a253eca4d2a992fb76b97` | yes |
| `massivetexts/ocsai2-12B-paper-lora` | adapter, step 9,500 | 1.08 GB, 9 files | `adapter_model.safetensors` `6ba9159e...6f71931`: equal to Step 0 | yes |
| `massivetexts/ocsai2-31B` | merged fp8 of the 31B (from `/gemma4_31b/fp8`) | 36.12 GB, 15 files | `model-00001-of-00002.safetensors` `77ebb0fecb1dd138e010ee662a90375053dfaa1c4e2e5ed16bb8a9487cadf98d`; `model-00002-of-00002.safetensors` `f727cff8fd7d2843868f1e9d715e6b1de2233bdcecbd3d49d50e647e9544d3c6` | yes |
| `massivetexts/ocsai2-31B-lora` | adapter, step 9,500 | 1.99 GB, 9 files | `adapter_model.safetensors` `fc0c463a...c1acf46`: equal to Step 0 | yes |
| `massivetexts/ocsai2-qwen-9B-paper` | merged fp8 of Qwen 3.5 9B (from `/qwen35_9b/fp8`) | 11.03 GB, 15 files | `model.safetensors` `cd5b3e49ba69e49850c6ac432b60055337f5c8ca88f523135a40591577ffb4eb` | yes |
| `massivetexts/ocsai2-qwen-9B-paper-lora` | adapter, step 8,000 | 0.71 GB, 9 files | `adapter_model.safetensors` `b0b81810...f8c5a9a`: equal to Step 0 | yes |

All eight are private (checked through the API after the last upload). Total 82.1 GB.

Each repository also has `README.md` (the model card), `LICENSE` (Apache 2.0 text) and `NOTICE`
(base model, its licence, and what was changed). Adapter repositories hold
`adapter_config.json`, `adapter_model.safetensors`, the tokenizer files and the chat template.
Left out on purpose: `training_args.bin`, the auto-generated PEFT readme, the `reference_*.json`
and `parity_*.json` files beside the merged folders (they hold test responses), and all bf16 and
4-bit copies.

**Verification.** After each upload the SHA-256 that Hugging Face stores for the file was read
back from the Hub and compared with the hash of the file as downloaded from Modal. For the
adapters I also downloaded `adapter_config.json` from each repository and compared it with the
local copy.

Results: all four adapter hashes on the Hub equal the Step 0 hashes, and all four
`adapter_config.json` files are byte-identical to the local copies (base model ids
`google/gemma-4-31B-it`, `google/gemma-4-12B-it`, `Qwen/Qwen3.5-9B`). All five merged weight files
on the Hub have the hash of the file read from the Modal volume. I also read `serving_info.json`
back from each merged repository: each names the adapter and step in the inventory. The two 12B
merged files have different hashes, as they should.

Two uploads hit a network error part way (the first 31B file and the Qwen file). Both were
retried, resumed, and then verified by hash like the rest.


The model cards are in `docs/model-cards/` in this pull request, with the script that writes
them. Results in the cards come from the saved eval CSVs, recomputed today against the corrected
Silvia targets, because the `metadata.json` files were written before that correction and differ
in the third decimal:

| | weighted@5 *r* / RMSE | top-1 *r* / RMSE |
|---|---|---|
| Gemma 4 31B | .836 / 0.446 | .814 / 0.483 |
| Gemma 4 12B, paper split | .815 / 0.474 | .787 / 0.521 |
| Qwen 3.5 9B | .801 / 0.486 | .766 / 0.539 |
| GPT-4.1-mini (reference) | .824 / 0.461 | .791 / 0.514 |

These match the paper's `figures/open_models_metrics.csv`. Per-language figures in the cards are
from the paper's `figures/rmse_audit_by_language.csv`. The all-data 12B card cites its paper-split
twin and says so, and notes that the twin used learning rate 5e-5 where the all-data run used 3e-5.

**Checked without a GPU.** The card's example prompt was rendered with each uploaded tokenizer and
chat template and `enable_thinking=False`: all four end with the `prompt_tail` that training
recorded, and the candidates `1.0`, `4.3` and `5.0` are three tokens each, as the readout assumes.

**Not run.** No GPU was used today, so the code examples have not loaded the weights from the Hub.
A first load from the Hub (a few cents on an L4) is the one check left before the release.

**Qwen 3.5 9B is included** (decided by Peter, 2026-12-24): its two cards are in `docs/model-cards/`
and the guide lists it.

## 3. What is still missing for a public release

- **Peter's decisions:** the model list and names are settled (Qwen 3.5 9B is in; the 31B keeps
  the short name). Still open: making the repositories public, and the licence for the fine-tunes. The cards say Apache 2.0, the same as the `ocsai-1-*` repositories;
  change it before going public if you want something else.
- **A load test from the Hub** for each merged repository (not run; needs a GPU, a few cents each
  for the 12B, under a dollar for the 31B).
- **Merged weights:** fp8 copies exist for all four models, so no merge or quantize job is
  needed. Nothing is missing here. bf16 merged copies exist on Modal but were not uploaded (62 GB
  for the 31B); say if you want them.
- **A held-out result for the all-data 12B** does not exist and cannot: it trained on the test
  set. The card says this.
- **The paper citation** is "paper in preparation" with no link.
- **The site page** `/ocsai/self-host` still says the weights are not published and to write for
  access (section 8). It needs new text at release.
- **Base model revision.** The runs did not pin one. The cards give today's revision of each base
  repository; each base was last changed before the training runs (31B 2026-07-20, 12B 2026-10-30,
  Qwen 2026-03-02), so it is the one that was used.

## 4. Licence findings (read 2026-12-24)

- **Gemma 4 (`google/gemma-4-31B-it`, `google/gemma-4-12B-it`).** The model cards say
  `license: apache-2.0` and link to `ai.google.dev/gemma/docs/gemma_4_license`, which now redirects
  to `gemma.ai/resources/apache-2/`: the plain Apache License 2.0 text, nothing added. The older
  Gemma Terms of Use page (last modified 2026-04-01) says it applies to the models in its appendix
  and "For Gemma 4 terms, see the Gemma 4 license"; Gemma 4 is not in the appendix. The Prohibited
  Use Policy is tied to those older terms and does not mention Gemma 4. The repositories are not
  gated and have no LICENSE or NOTICE file.
- **Qwen 3.5 9B (`Qwen/Qwen3.5-9B`).** `license: apache-2.0`, with a LICENSE file (Apache 2.0,
  "Copyright 2026 Alibaba Cloud"). Not gated, no NOTICE file.
- **What a derived adapter or merged copy must carry** (Apache 2.0, section 4): a copy of the
  licence; the base's attribution notices; a statement that the files were changed; and the
  base's NOTICE file if it has one (neither does). Each repository therefore has the Apache
  LICENSE and a NOTICE that names the base model and revision, its licence, Alibaba Cloud's
  copyright line for Qwen, and the changes (adapter merged, quantized to fp8). An adapter holds no
  base weights, so strictly it is our own work; the same files are in the adapter repositories
  anyway.
- Apache 2.0 lets us license our own changes as we choose. The cards use Apache 2.0.
- One caution: `gemma.ai` is where Google's own page redirects, but it is not a google.com
  address. Worth one look by a person before the release.

## 5. Names

Uploaded as:

| Repository | What |
|---|---|
| `massivetexts/ocsai2-12B`, `massivetexts/ocsai2-12B-lora` | Gemma 4 12B, all data (the site's `ocsai2-12B`) |
| `massivetexts/ocsai2-12B-paper`, `massivetexts/ocsai2-12B-paper-lora` | Gemma 4 12B, paper split (the site's `ocsai2-12B-paper`) |
| `massivetexts/ocsai2-31B`, `massivetexts/ocsai2-31B-lora` | Gemma 4 31B, paper split |
| `massivetexts/ocsai2-qwen-9B-paper`, `massivetexts/ocsai2-qwen-9B-paper-lora` | Qwen 3.5 9B, paper split |

Why two repositories per model: the serve path (`OCSAI_MODEL=<id>`, and vLLM itself) loads from
the repository root, so the merged weights have to sit at the root. The plain name goes to the
copy people will serve; the adapter gets `-lora`.

Recommendations:

1. **No version in the name.** Keep the site names. Mark versions with Hugging Face revisions
   (a tag such as `v1` on the release commit), and give the revision in the paper and in
   `OCSAI_MODEL_REVISION`. A later retrain of the same base (for example the 12B with synthetic
   data) then either replaces `main` under a new tag or, if both must stay servable, takes a
   suffix that says what changed. A version number in the name would also have to change the
   site's model names and cache keys.
2. **The 31B keeps the short name (decided by Peter, 2026-12-24).** `-paper` marks the
   split-trained 12B and Qwen, but the 31B, also split-trained, stays `ocsai2-31B`. If an all-data
   31B is trained later it takes `-all` (`ocsai2-31B-all`).
3. **Non-Gemma bases name the family:** `ocsai2-qwen-9B-paper`. The Gemma models keep the bare
   size because the site already uses those names.
4. House style differs slightly from `ocsai-1-*` (`ocsai2` with no hyphen). I followed the site.

## 6. What changed in pull request 5

Branch `organisciak/ocsai2-31b-self-host` in `massivetexts/ocsai` (local `ocsai-py`; the task
named `ocs-online`, which is a different repository). Docs, plus one line of code.

- `docs/self-hosting-ocsai2.md`
  - The model table gives the Hugging Face ids, marked private until the release, and adds
    `ocsai2-12B-paper`. fp8 size of the 31B corrected from 33 to 36 GB.
  - **31B speed is now measured where logs exist**: 10.0 rows/s for the fp8 weights on vLLM 0.35
    on one L40S (50,545 rows, 12/19, 2.5-minute load); 12.6 and 5.9 rows/s for the adapter on the
    bf16 base in transformers on an H200 (14,430 short and 39,258 long prompts, 12/22). Both are
    bulk scoring, not served requests, and the guide says so. Still labelled estimates: A100,
    H100, one warm response, and the cold start through the Modal app.
  - **New section, "Real-time scoring without the power-up wait"**: the site's two-minute wait,
    the 503 `powering_up` answer and how to retry, the wake call and its limits; a warm copy on
    Modal (one session, a schedule, a longer idle window, always on) with costs; your own GPU;
    the in-browser Ocsai 1 models for English Alternate Uses.
  - Prices re-read today. They have not changed since 12/18, but the guide's figures were GPU
    only: an L4 container is $0.96 an hour (not $0.80), and an L40S with 64 GiB is $2.60 (not
    $2.20).
  - "Nothing bills while idle" was wrong and is replaced by the idle cost (section 7).
- `SELF_HOST_AGENT.md`: the model list with ids, an access check for the private repositories, the
  corrected costs, and a new step 7 that walks someone through a real-time setup. The rule
  against keep-warm jobs now allows them when the person asks and agrees to the cost.
- `docs/model-cards/`: the eight cards and the generator.
- `scripts/serving/ocsai2_vllm_modal.py`: one setting, `scaledown_window=2` on `reconcile` (section 7).
- This report.

Costs of a warm container, from today's list prices (GPU + 2 cores + memory):

| | per hour | 3-hour session | weekdays 08-18 (217 h/month) | always on (730 h/month) |
|---|---|---|---|---|
| `ocsai2-12B`, fp8, L4, 16 GiB | $0.96 | $2.90 | about $210 | about $705 |
| `ocsai2-31B`, fp8, L40S, 64 GiB | $2.60 | $7.80 | about $565 | about $1,895 |

**One gap found while writing the real-time section.** The Modal app has no always-on setting.
`min_containers` is fixed at 0 and the `reconcile` cron resets it every 5 minutes unless a wake
window is open or `OCSAI_WARM_CRON` is set. The guide documents what exists: `/wake` (up to 180
minutes, repeatable), `OCSAI_WARM_CRON`, and `OCSAI_SCALEDOWN_S` up to 3600. For "always on" it
gives an all-day warm cron and says plainly that it can restart around midnight and was only
tested for a short period. A real `OCSAI_MIN_CONTAINERS` setting is about ten lines in
`state.py` and the Modal script; I did not add it because it could not be tested without a
deploy. Say if you want it.

## 7. The idle cost of the serving apps (read only)

- **What it is.** In each of `ocsai2-serve` and `ocsai2-serve-paper`, the `reconcile` function
  (`scripts/serving/ocsai2_vllm_modal.py`, `schedule=modal.Period(minutes=5)`, 0.25 core, 512 MiB).
  The app logs show `reconcile: reset` every 5 minutes. Sampling `modal container list` showed one
  container per app starting on each 5-minute mark and living about 120 seconds, although the
  function finishes in under a second. The logs of one such container, read while it was alive,
  contain only `reconcile:` lines, so it is this function and not `control`.
- **The arithmetic matches the bill.** 288 runs a day at 120 s is 40% of the day: 0.25 core at
  $0.0000131 is $0.113 and 0.5 GiB at $0.00000222 is $0.038, $0.15 together. Yesterday's bill for
  `ocsai2-serve`: CPU $0.114, memory $0.039.
- **It is not the `control` endpoint and not a GPU.** No GPU container was running.
- **Can it go to zero?** Not quite, without giving something up. The cron is what ends a wake
  window and what resets `min_containers` if a `/wake` call fails half way, so removing it risks a
  GPU left on. It does not take part in waking: `/wake`, `/warm` and a scoring request start the
  model by themselves, so the wake path would not slow down. Cheaper options, none tested:
  - give `reconcile` a short `scaledown_window` (Modal allows 2 s). If the two minutes are idle
    time after the call, as they appear to be, the container would live a few seconds per run and
    the cost would fall to a cent or two a day. I could not confirm where the 120 seconds come
    from: `reconcile` sets no idle window and Modal's default is 60 seconds, so try this on a test
    app and watch the container before relying on it;
  - run it every 15 minutes: a third of the cost, and a wake window can then overrun by up to 15
    minutes of GPU time (about $0.24 on an L4);
  - true zero: drop the cron and reconcile from the `control` endpoint when it is called, plus a
    one-off timer at the end of each wake window. That loses the failsafe when nobody calls.
- **Tested 2026-12-24 (evening), on Peter's go.** I added `scaledown_window=2` to `reconcile` and
  deployed the script as a separate app, `ocsai2-serve-idletest` (CPU only; no GPU started). Over
  three runs its container lived 36 to 38 seconds, against 120 on the two live apps sampled at the
  same time. That is about $0.05 a day per app in place of $0.15. It does not reach 2 seconds: the
  rest is the container starting and stopping. The test app is stopped; it cost under a cent. The
  change is in this pull request. **The two live apps still run the old setting** and pick the
  change up at their next deploy.
- **Nothing was changed on the deployed apps.** The guide now tells self-hosters to expect about
  $0.05 a day per deployed app (with the change), and that `modal app stop` ends it.
- For scale: two apps are $0.30 a day, about $9 a month.

## 8. Where the site points to this guide

Read from `ocs-online-js` (`origin/main` at 018a641, 2026-12-22) and the live site.

- **The page exists and is live**: `https://openscoring.du.edu/ocsai/self-host` returns 200. Code:
  `src/app/ocsai/self-host/page.tsx`, text in `src/content/selfHost.ts`.
- **It links to** `github.com/massivetexts/ocsai/blob/main/SELF_HOST_AGENT.md`,
  `.../blob/main/docs/self-hosting-ocsai2.md`, the repository itself, and
  `mailto:peter.organisciak@du.edu`. Both guide links resolve today (to the versions on `main`,
  from before this pull request).
- **It is linked from** the cooldown messages (`wakeGuard.ts`, `self_host_url` in the 429 and 503
  answers, default `<site>/ocsai/self-host`, override `OCSAI2_SELF_HOST_URL`), the paused notice on
  the scoring page, and `src/content/modelTransition.ts` ("run Ocsai 2 yourself").
- **What is out of date on it once the repositories go public:** the "Getting the model" section
  says the weights are not published and to write for access (there is a `TODO(Peter)` in the
  file); and "about $0.80 an hour while it runs, nothing while idle" should become $0.96 and the
  small idle cost. I did not change that repository.

## 9. Paid items

- **Compute: under one cent.** No GPU, no training, no merge or quantize job. One CPU-only test
  app ran its housekeeping job for about 20 minutes (section 7).
- **Hugging Face:** private storage in the `massivetexts` org, about 82 GB. No charge was shown;
  whether the org's plan has a private-storage limit was not checked.
- **Modal egress, possibly.** About 85 GB was downloaded from Modal volumes to this Mac. Modal's
  pricing page lists egress at $0.04 per GiB with a plan allowance, and yesterday's bill shows a
  "Network Egress" line on an app. If volume downloads are billed in full that is at most about
  **$3.40**. Modal's billing report for 2026-12-24 (UTC), the day of the downloads, shows no egress line and no charge other than the two serving apps' usual $0.15 each, so nothing was billed as far as the report shows.

## 10. Notes

- The Hugging Face token was used in place through the existing login. It was not printed, copied
  or sent to Modal.
- Temporary copies of the adapters (7.4 GB) are in a temporary folder on the Mac Mini, outside
  the synced folders, and can be deleted. The large merged files were removed after each verified
  upload.

## 11. Load test and public release (2026-12-25)

Peter approved all four models as named, under Apache 2.0, to go public once a load test passed.
The pass rule was fixed beforehand: the card's example code runs without edits, and the scores
correlate at r of at least .995 with the saved fp8 scores for that model.

### Checks before the test (no cost)

- **Commit history, all eight repositories:** two to four commits each, and no file was ever
  uploaded and then removed. No history rewrite was needed.
- **Small files, all eight:** no local paths, account or user names, e-mail addresses, tokens or
  participant responses. Left in, judged harmless: training run names in the cards and NOTICE
  files (for example `appb-20261217/gemma4_12b_lora64`), and in each merged repository's
  `serving_info.json` the adapter's volume path and the training file name
  (`/runs/data/cluster_split_train_lg.jsonl` or `cluster_split_all_lg.jsonl`).
- **Cards:** each Hub README was byte-identical to the card in `docs/model-cards/`, and none said
  "private".
- **Adapters:** each `adapter_config.json` names the right base (`google/gemma-4-31B-it`,
  `google/gemma-4-12B-it` twice, `Qwen/Qwen3.5-9B`), and every stored weight hash still equals
  section 1 and section 2.

### A fault the test found, and the fix

The first GPU run (Qwen 3.5 9B) loaded the model and answered, then the card's Python example
failed: `ModuleNotFoundError: No module named 'redis'`. On `main`, `ocsai.inference` imports the
Redis cache, and `redis` is only in the `dev` extra, so the card's `pip install -e ".[serve]"`
did not install it. By the rule this was a fail, so the test stopped with everything private and
the coordinator was asked. The decision was to fix and rerun from the start:

- the four merged cards and both guides now install `redis` on the same line
  (`pip install -e ".[serve]" "vllm>=0.35" redis`);
- pull request 5 makes the import lazy (`ocsai/cache/ocsai_redis_cache.py`), so after the merge
  the scorers import without `redis`. The cards keep `redis` on the install line because `main`
  does not have that fix until the merge.

The adapter cards were not affected.

### Results

Each run used the Modal secret `huggingface-secret` attached by name (its token reads the private
repositories; the value was never read out), and loaded the model **from the Hub by repository
id** with the card's own lines: the `git clone` and `pip install` at image build, then the card's
server line and Python example as written. The install resolved to vLLM 0.36.0 (torch 2.14.0,
transformers 5.27.1); the reference scores were made with vLLM 0.35.0. Then 500 test rows were
scored through the server and compared with the saved fp8 weighted@5 scores for the same rows.

| Model | GPU | Card code as written | r vs saved fp8 | RMSE vs saved fp8 | Largest difference | Result |
|---|---|---|---:|---:|---:|---|
| `ocsai2-qwen-9B-paper` | L4 | ran | .9995 | 0.022 | 0.20 | pass |
| `ocsai2-12B-paper` | L4 | ran | .99997 | 0.005 | 0.12 | pass |
| `ocsai2-12B` | L4 | ran | .999999 | 0.001 | 0.01 | pass |
| `ocsai2-31B` | L40S | ran | .9990 | 0.031 | 0.20 | pass |

- Rows: for the two 12B models and Qwen, the 500 rows of the test split drawn with seed 0 (the
  rows of the earlier parity and benchmark runs). For the 31B, the 500 rows of its 2026-12-19
  parity check, against the fp8 scores saved in that check.
- Reference files: `parity_gemma4_12b_all_fp8_n500_seed0.json`,
  `bench_gemma4_fp8_L4_snapshot.json`, `bench_qwen35_fp8_L4_snapshot.json` (in
  `reports/serving/` on the serving branch) and `ensemble/scores_g31/parity.json` on the
  `ocsai2-serving` volume.
- Time from container start to a ready server: 449 to 476 s on the L4 (Qwen and the 12B models),
  265 s on the L40S (31B). That includes the download and vLLM's first start with nothing cached,
  so it is the first-ever start a self-hoster sees, not the cold start of a deployed app.
- **Extra, after the release:** the adapter card's code for `ocsai2-12B-paper-lora` was run as
  written with **no token** on an L40S (peft 0.22.0, torch 2.16.0, transformers 5.27.1), base
  and adapter both from the Hub. Against the saved bf16 transformers reference for the same 500
  rows: r = .9995, RMSE = 0.022. The other three adapters were not loaded on a GPU.

### Public release

All eight repositories were set public and not gated on 2026-12-25, after the four passes.
Checked without a login: every repository page answers 200, every `config.json` or
`adapter_config.json` answers 200, the licence tag is `apache-2.0`, and every stored weight hash
equals sections 1 and 2. Each merged card now has a "Tested versions" line with the result above.

- https://huggingface.co/massivetexts/ocsai2-12B and https://huggingface.co/massivetexts/ocsai2-12B-lora
- https://huggingface.co/massivetexts/ocsai2-12B-paper and https://huggingface.co/massivetexts/ocsai2-12B-paper-lora
- https://huggingface.co/massivetexts/ocsai2-31B and https://huggingface.co/massivetexts/ocsai2-31B-lora
- https://huggingface.co/massivetexts/ocsai2-qwen-9B-paper and https://huggingface.co/massivetexts/ocsai2-qwen-9B-paper-lora

### Modal spend (cap $2.00)

From Modal's billing report for 2026-12-25, app `ocsai2-loadtest`, GPU, CPU, memory and egress:

| Run | GPU | Cost |
|---|---|---:|
| Access check of the secret, with a timed 11 GB download | none | $0.02 |
| Qwen 9B, first run (found the `redis` fault) | L4 | $0.17 |
| Qwen 9B, rerun | L4 | $0.20 |
| 12B paper | L4 | $0.20 |
| 12B all-data | L4 | $0.20 |
| 31B | L40S | $0.25 |
| Adapter check, 12B paper, no token | L40S | $0.20 |
| **Total** | | **$1.24** |

Every run was an ephemeral app that ended with the run; all seven show as stopped. Nothing was
deployed, and the two serving apps were not touched. Volumes were mounted read-only and nothing
on them was changed or deleted. The same day's bill also lists apps named `ocsai2-score-12b-smoke`,
`ocsai2-score-12b-paper` and `ocsai2-score-12b-all`; they are not from this task and were left
alone. The result of each passing run is saved in `reports/2026-12-25-ocsai2-loadtest-results.json`.

### Not done, and why

- **Site:** not changed, as instructed. Replacement text is below.
- **Three of the four adapters on a GPU:** not required; one was loaded as the extra.
- **Redeploying the two serving apps with the shorter idle window:** still waiting for a go.
- **Pinning vLLM:** the cards keep `vllm>=0.35` and state the two tested versions.

### Replacement text for the site page `/ocsai/self-host` (for the cutover)

In `src/content/selfHost.ts`, replace the section "## Getting the model" with:

```markdown
## Getting the model

The model weights are on Hugging Face, public and under the Apache 2.0 licence. No account is
needed to download them.

- [massivetexts/ocsai2-12B](https://huggingface.co/massivetexts/ocsai2-12B): the model to use
  for scoring, trained on all the data. This site serves it. It runs on a 24 GB GPU.
- [massivetexts/ocsai2-12B-paper](https://huggingface.co/massivetexts/ocsai2-12B-paper): the same
  base trained on the paper's training split only, for checking the paper's held-out results.
  This site serves it too.
- [massivetexts/ocsai2-31B](https://huggingface.co/massivetexts/ocsai2-31B): the paper's main
  model. It needs a 48 GB GPU, and this site does not serve it.
- [massivetexts/ocsai2-qwen-9B-paper](https://huggingface.co/massivetexts/ocsai2-qwen-9B-paper):
  the Qwen 3.5 9B model from the paper. It runs on a 24 GB GPU, and this site does not serve it.

Each is the merged model in 8-bit, ready to serve. The LoRA adapter alone is in a second
repository with `-lora` added to the name. Each model card gives the prompt format, how the score
is read out, the results and code that runs as written.
```

In the same file, replace "about $0.80 an hour while it runs, nothing while idle" with
"about $0.96 an hour while it runs, and about $0.05 a day while idle". The idle figure assumes
pull request 5 is merged; on `main` today it is about $0.15 a day. Also remove the `TODO(Peter)`
comment at the top of the file, which this text resolves.
