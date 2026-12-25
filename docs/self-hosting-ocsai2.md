# Self-hosting the open Ocsai 2 model

**Using a coding agent (Claude Code, Codex, Cursor…)?** Give it this link and it will talk you
through setup: [`SELF_HOST_AGENT.md`](../SELF_HOST_AGENT.md).

You need the model weights: a Hugging Face repo id you can read (listed under "Which model"), or a
folder on disk. Two ways to serve them, with the same HTTP interface: on Modal (section A) or on
your own GPU (section B). If someone will be waiting on each score, read
[Real-time scoring](#real-time-scoring-without-the-power-up-wait) first.

## Which model

"Ocsai 2" is the training method; each open model is named for it and its base model's size.

| Model | Base | Trained on | Weights to serve (fp8) | GPU for fp8 | On openscoring.du.edu |
|---|---|---|---|---|---|
| `ocsai2-12B` | Gemma 4 12B | all data | [`massivetexts/ocsai2-12B`](https://huggingface.co/massivetexts/ocsai2-12B), 15 GB | 24 GB or more (L4, A10, RTX 3090/4090) | yes |
| `ocsai2-12B-paper` | Gemma 4 12B | the paper's training split | [`massivetexts/ocsai2-12B-paper`](https://huggingface.co/massivetexts/ocsai2-12B-paper), 15 GB | 24 GB or more | yes |
| `ocsai2-31B` | Gemma 4 31B | the paper's training split | [`massivetexts/ocsai2-31B`](https://huggingface.co/massivetexts/ocsai2-31B), 36 GB | 48 GB or more (L40S 48 GB, A100 80 GB, H100) | no: run it yourself |
| `ocsai2-qwen-9B-paper` | Qwen 3.5 9B | the paper's training split | [`massivetexts/ocsai2-qwen-9B-paper`](https://huggingface.co/massivetexts/ocsai2-qwen-9B-paper), 11 GB | 24 GB or more | no: run it yourself |

Each repository holds the merged model in 8-bit (fp8), ready for vLLM, with a model card that gives
the prompt format, the score readout and the results. The LoRA adapter alone is in a second
repository with `-lora` added to the name (for example `massivetexts/ocsai2-31B-lora`).

**The repositories are public and not gated**, under Apache 2.0: no Hugging Face account or token
is needed to download them. The example code on each merged model's card was run as written from the Hub on
2026-12-25 (vLLM 0.36.0; the scores matched the saved vLLM 0.35.0 scores at r = .999 or better on
500 test rows for every model).
Where a command says `<hf-org>/<model>`, put one of these ids.

A model trained on the paper's training split only has `-paper` in its name, except `ocsai2-31B`,
which is the paper's main model and keeps the short name. `ocsai2-12B` is the one to use for scoring. `ocsai2-12B-paper` exists so the paper's held-out
results can be reproduced: it never saw the test set, and `ocsai2-12B` did.
`ocsai2-qwen-9B-paper` is the smallest and scores a little lower than the 12B (the model cards give
the numbers); it measured 8.79 rows/s in fp8 on an L4.

Use the model's name as its variant label (`OCSAI_VARIANT` on Modal, `--variant` on your own GPU,
and `OCSAI2_OPEN_VARIANT` in the client), so scores from the two models are never mixed in a cache.

**ocsai2-31B speed.** Two measurements, both of scoring a file in bulk on one GPU, neither of a
person waiting on single requests:

| What ran | GPU | Responses | Speed |
|---|---|---|---|
| fp8 weights on vLLM 0.35, with the same score readout the server uses (2026-12-19) | L40S 48 GB | 50,545 (mean prompt 95 tokens) | **10.0 rows/s**, steady; model load 2.5 minutes |
| LoRA adapter on the bf16 base, transformers, batch scoring (2026-12-22) | H200 | 14,430 short prompts (mean 76 tokens) | 12.6 rows/s |
| the same run | H200 | 39,258 longer prompts (mean 160 tokens) | 5.9 rows/s; model load took 1.6 minutes in this run and 3.9 in a shorter one before it |

On the L40S that is 1,000 responses in about 1 minute 40 seconds, and about $0.075 per 1,000
responses on the container that run used (an L40S with 4 CPU cores and 64 GiB, $2.70 an hour; the
deploy in section A asks for 2 cores, $2.60 an hour). Speed falls as prompts get longer: the second run
shows it halving when prompts double. For comparison, `ocsai2-12B` measured 6.85 rows/s in fp8 on
an L4 and 18.3 rows/s in bf16 on an L40S.

Still **estimates, not measured**, for the 31B: an A100 80 GB (expect 6 to 10 rows/s; it runs fp8
weights without fp8 compute), an H100 (expect 20 to 30), the time for one response on a warm
server (expect under a second; the 12B takes 0.37 s on an L4 and 0.19 s on an L40S), and a cold
start through the Modal app in section A (expect 3 to 4 minutes, from the 2.5-minute load above
plus the time Modal takes to start a container). bf16 weights (about 62 GB) need an 80 GB GPU and
are not published.

## A. Modal (no GPU of your own; scales to zero)

```bash
pip install modal && modal setup           # your own Modal account
git clone https://github.com/massivetexts/ocsai && cd ocsai
OCSAI_MODEL=<hf-org>/<model> modal deploy scripts/serving/ocsai2_vllm_modal.py
```

- A gated or private Hub repo: create a Modal secret holding `HF_TOKEN`
  (`modal secret create my-hf HF_TOKEN=…`, typed in your own terminal) and add
  `OCSAI_HF_SECRET=my-hf`. Pin a revision with `OCSAI_MODEL_REVISION`.
- Weights on disk: `modal volume put ocsai2-serving <local-folder> /mymodel`, then
  `OCSAI_MODEL=/store/mymodel`.
- Defaults: one L4 GPU (`OCSAI_GPU`), at most 2 containers, idle shutdown after 5 minutes
  (`OCSAI_SCALEDOWN_S=300`). All settings are in the script's docstring.
- **Cost:** you pay for the GPU only while a GPU container runs: about $0.96 per hour for an L4
  with its 2 CPU cores and 16 GiB of memory ($0.74 for the GPU alone; prices read from
  [modal.com/pricing](https://modal.com/pricing) on 2026-12-24, so check them). Each start after an
  idle period takes 1.5-2 minutes, which is billed.
- **Idle cost: about $0.05 a day, not zero.** A deployed app runs a small CPU-only housekeeping
  job (`reconcile`) every 5 minutes, which ends keep-warm windows and makes sure the GPU is
  released. Each run keeps a quarter-core container alive for about 37 seconds (measured), which
  comes to about $0.05 a day or $1.40 a month per app at list prices. To pay nothing at all
  between studies, stop the app (`modal app stop ocsai2-serve`) and deploy it again when you need
  it.
- **Auth:** both endpoints require Modal proxy auth. Create a token in the Modal dashboard
  (Settings → Proxy Auth Tokens) and give it to the client as `OCSAI2_OPEN_KEY` /
  `OCSAI2_OPEN_SECRET`.
- Stop it any time: `modal app stop ocsai2-serve`.
- **ocsai2-31B on Modal:** add `OCSAI_GPU=L40S OCSAI_MEMORY_MB=65536 OCSAI_VARIANT=ocsai2-31B`
  (an A100-80GB or H100 also works). An L40S costs $1.99 per hour on Modal, and $2.60 with 2 CPU
  cores and the 64 GiB of memory (prices of 2026-12-24). Each cold start bills an estimated 3 to 4
  minutes. The first start also downloads the 36 GB of weights into the cache volume, so it takes
  longer.

## B. Your own GPU with vLLM

An NVIDIA GPU with 24 GB or more for the fp8 `ocsai2-12B` (L4, A10, RTX 3090/4090); its bf16
weights need about 48 GB. `ocsai2-31B` needs 48 GB or more for fp8 (L40S 48 GB, A100 80 GB, H100)
and an 80 GB GPU for bf16. Only the fp8 weights are published.

```bash
pip install -e ".[serve]" "vllm>=0.35" redis
export OCSAI2_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python scripts/serving/ocsai2_vllm_server.py --model <path or hf id> --variant ocsai2-12B --port 8000
# or the 31B, on a 48 GB+ GPU:
python scripts/serving/ocsai2_vllm_server.py --model <path or hf id> --variant ocsai2-31B --port 8000
```

It listens on 127.0.0.1 by default. Use `--host 0.0.0.0` only behind a firewall and with a token.

## Real-time scoring without the power-up wait

Some studies need a score while a participant waits, for example a live intervention that gives
feedback on each idea. A model that has to power up first cannot do that. Four ways to get an
immediate answer, from least to most setup:

### 1. On openscoring.du.edu: wake the model before the session

The site's Ocsai 2 runs on a shared GPU that sleeps when nobody is scoring. From cold it takes
**about two minutes** to power up. A scoring request that arrives while it is starting is not
queued: it gets HTTP **503** with `"status": "powering_up"`, a `Retry-After` header in seconds, and
starts the model. Wait that long and send the request again; waiting does not count against rate
limits. The site's [API documentation](https://openscoring.du.edu/docs) has a retry loop.

If you have an API key, you can power the model up ahead of time and hold it:

```bash
curl -X POST 'https://openscoring.du.edu/llm/wake' -H 'X-API-KEY: <your key>' -d 'minutes=45'
```

`minutes` is 15 by default and 180 at most. Call it a few minutes before the session starts, and
again before the window ends if the session runs long. `GET /llm/status` tells you whether the
model is `cold`, `warming` or `ready` without waking it.

The limits, which are the site's defaults at the time of writing and may change:

- all wake windows together are capped at 8 warm hours per day (UTC), shared by every user; past
  the cap the model still starts, but with the normal 5-minute idle window;
- each key or address may power the model up 20 times a day and hold it idle for 180 minutes a
  day; past that it is paused for 12 hours;
- a warm GPU costs the project real money, so wake it only for sessions that need it.

That makes the site a fit for an occasional session and a poor fit for a study that runs all day
or for many weeks. For those, run your own copy.

### 2. Your own copy on Modal, kept warm

Deploy as in section A, then choose how it stays warm. A warm container answers one response in
well under a second (measured for `ocsai2-12B`: 0.37 s on an L4).

| How | Setting | Use it for |
|---|---|---|
| Warm for one session | `POST <control URL>/wake` with `{"minutes": 120}` (at most 180; call again to extend), a few minutes before the session. It returns to zero by itself. `POST /sleep` ends it early. | a study session at a known time |
| Warm on a schedule | deploy with `OCSAI_WARM_CRON="0 8 * * 1-5|0 18 * * 1-5"` (start and stop times as cron lines; timezone in `OCSAI_WARM_TZ`, default America/Denver) | lab hours every weekday |
| Longer idle window | deploy with `OCSAI_SCALEDOWN_S=3600` (one hour, Modal's maximum) | sessions with gaps between participants: it stays up as long as requests come at least hourly |
| Always on | `OCSAI_WARM_CRON="0 0 * * *|55 23 * * *"` holds one container all day. There is no single always-on switch: the warm period starts at the next midnight after you deploy (until then the app scales to zero as usual; `/wake` covers at most 180 minutes a call), and between 23:55 and midnight the container can stop if idle and start again. The schedule mechanism was tested by hand for a short period, not for a full day. | a service that must answer at any hour |

Do not mix a warm schedule with `/wake` calls on the same app: the housekeeping job would end the
schedule's warm period when the wake window ends.

What a warm container costs at Modal's list prices (read 2026-12-24; GPU plus 2 CPU cores and
memory, no region pinning):

| | per warm hour | a 3-hour session | weekdays 08:00-18:00 (about 217 h a month) | always on (730 h a month) |
|---|---|---|---|---|
| `ocsai2-12B`, fp8 on an L4 (16 GiB) | $0.96 | $2.90 | about $210 | about $705 |
| `ocsai2-31B`, fp8 on an L40S (64 GiB) | $2.60 | $7.80 | about $565 | about $1,895 |

One container scores one request at a time. If several participants will score at the same
moment, raise `OCSAI_MAX_CONTAINERS` (default 2); only the first container is kept warm, so the
others start cold when they are needed.

### 3. Your own GPU

A server on your own GPU (section B) is warm for as long as the process runs: there is no
power-up wait after the first load (a minute or two for the 12B) and no hourly charge. This is the
simplest real-time setup if your lab has a 24 GB card for `ocsai2-12B` or a 48 GB card for
`ocsai2-31B`. Keep it bound to 127.0.0.1 or behind your firewall with a token.

### 4. English Alternate Uses only: the in-browser Ocsai 1 models

For English Alternate Uses responses, [openscoring.du.edu/ocsai/local](https://openscoring.du.edu/ocsai/local)
scores in the browser with small Ocsai 1 models. They answer at once, need no GPU, no key and no
server, and the responses never leave the computer. They are a different and much smaller model
than Ocsai 2: English only, trained on Alternate Uses, and weaker on prompts they have not seen.
Their scores are not interchangeable with Ocsai 2 scores, so do not mix the two in one analysis.

## Point the client at it

```bash
export OCSAI2_OPEN_URL=https://<workspace>--ocsai2-serve-scorer-web.modal.run   # or http://127.0.0.1:8000
export OCSAI2_OPEN_CONTROL_URL=https://<workspace>--ocsai2-serve-control.modal.run  # Modal only, optional
export OCSAI2_OPEN_KEY=… OCSAI2_OPEN_SECRET=…    # Modal proxy-auth token
# or: export OCSAI2_OPEN_TOKEN=…                 # the vLLM server's OCSAI2_SERVER_TOKEN
export OCSAI2_OPEN_VARIANT=ocsai2-12B           # the label the server reports (GET /ping), e.g. ocsai2-31B
```

```python
import pandas as pd
from ocsai.inference import Open_Ocsai2_Scorer

df = pd.DataFrame({"type": ["uses"], "prompt": ["brick"], "response": ["a doorstop"]})
scorer = Open_Ocsai2_Scorer()
scorer.originality_df(df, model="ocsai2-open", top_probs=5, score_name="originality")
```

`top_probs=5` gives weighted@5 with a confidence, as openscoring.du.edu reports it; `top_probs=0`
gives the most likely score. The first call after an idle period waits through the cold start.
The `/status`, `/wake` and `/sleep` routes of the Modal control endpoint are described in
`scripts/serving/ocsai2_vllm_modal.py`.

## Weighted scores and confidence

Weighted probabilistic scoring works as it does with the GPT-4.1 Ocsai 2 models, through the
same code (`Base_Prompter.probability_scores`), and the definitions match:

| | open server field | ocsai-py / OCS (GPT and open alike) |
|---|---|---|
| weighted@5: probability-weighted mean of the 5 most likely scores | `score_5` (= `weighted5`) | `top_probs=5`: `originality`; the n = 5 entry of `progressive_weighted=True` (the papers' `score_5`) |
| its confidence: summed absolute probability of those 5 | `confidence_5` (= `top5_mass`) | `confidence`; the papers' `confidence_5` |
| top-1 and its probability | `top`, `top_confidence` | `top_probs=0` (no confidence, as for GPT without logprobs) |

`score(..., top_probs=5, progressive_weighted=True)` gives `score_n` / `confidence_n` for
n = 2-5. The server's `confidence` field is different: the top score's probability normalised
over the 41 candidates, kept because the paper's evaluation reports it.

**The full distribution.** GPT's API returns at most the 20 most likely tokens. The open model
scores every candidate from 1.0 to 5.0, so you can have all 41 log-probabilities per response:

```python
dist = scorer.candidate_distribution_df(df, model="ocsai2-open")   # lp_1.0 ... lp_5.0
```

Over HTTP, add `"all_candidates": true` to the `/score` body.
