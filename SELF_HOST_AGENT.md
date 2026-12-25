# Self-hosting Ocsai 2: instructions for a coding agent

You are a coding agent (Claude Code, Codex, Cursor or similar) helping a person run the open
Ocsai 2 originality-scoring model on their own infrastructure, then score with it from Python.
The short human guide is [`docs/self-hosting-ocsai2.md`](docs/self-hosting-ocsai2.md). Work
through the steps below in order. Run commands yourself; do not hand the person commands you
could run.

## Ground rules

- **Never ask the person to paste a token, key or secret into the chat**, and never print one.
  When a credential is needed, tell them where to create it and have them put it in their own
  terminal or a `.env` file you do not read back (for example `read -s` in their shell, or an
  editor). Check that a variable is set with `test -n "$VAR" && echo set`, never by echoing it.
- **Explain the cost and get a yes before anything that bills** (a Modal deploy, a first scoring
  call, a `/wake`, a warm schedule).
- Ask the person only for what you cannot do: signing up, logging in through a browser, adding
  a payment method, choosing a GPU or budget, and supplying model weights they have access to.
- This repo does not include model weights; they are on Hugging Face (step 1). Do not upload
  weights anywhere.
- Leave the server scaled to zero when you finish (Modal does this on its own after the idle
  window). Do not start polling loops. Keep it warm only when the person asks for real-time scoring
  and has agreed to the hourly cost, and only with the settings in step 7.

## 1. Choose where it runs

Ask one question: **Modal (cloud GPU, pay per second, nothing to install on a GPU machine) or
their own NVIDIA GPU?** If they are unsure, recommend Modal. Also ask which weights to serve:
a Hugging Face repo id they can read, or a local folder. Note whether the repo is gated or private.

Then which model. "Ocsai 2" is the training method; the models are named for it and their base
model's size:

- `ocsai2-12B` (Gemma 4 12B, fp8 15 GB, Hugging Face id [`massivetexts/ocsai2-12B`](https://huggingface.co/massivetexts/ocsai2-12B)): runs on a
  24 GB GPU. The same model openscoring.du.edu serves. Recommend it unless they ask for another.
- `ocsai2-12B-paper` ([`massivetexts/ocsai2-12B-paper`](https://huggingface.co/massivetexts/ocsai2-12B-paper)): the same base trained on the paper's
  training split only. Only for reproducing the paper's held-out results.
- `ocsai2-qwen-9B-paper` (Qwen 3.5 9B, fp8 11 GB, [`massivetexts/ocsai2-qwen-9B-paper`](https://huggingface.co/massivetexts/ocsai2-qwen-9B-paper)): a smaller
  model on a different base, trained on the paper's training split; runs on a 24 GB GPU and scores
  a little lower than the 12B. openscoring.du.edu does not serve it.
- `ocsai2-31B` (Gemma 4 31B, fp8 36 GB, [`massivetexts/ocsai2-31B`](https://huggingface.co/massivetexts/ocsai2-31B)): needs a 48 GB or larger GPU
  (L40S 48 GB, A100 80 GB, H100). openscoring.du.edu does not serve it. Measured in bulk scoring:
  10.0 rows/s in fp8 on one L40S with vLLM. An H100 (20 to 30 rows/s) and the 3 to 4 minute cold
  start on Modal are estimates.

**The Hugging Face repositories are public and not gated** (Apache 2.0, since 2026-12-25), so no
Hugging Face login or token is needed. Check that this machine can reach them before anything
else: `hf models info massivetexts/ocsai2-12B`. If that fails, it is a network problem, not an
access problem: say so plainly. Use the
model's name as the variant label throughout (`OCSAI_VARIANT`, `--variant`,
`OCSAI2_OPEN_VARIANT`).

Ask early whether **someone will be waiting on each score** (a live study, feedback to a
participant). If so, the default scale-to-zero setup is wrong for them: finish the setup, then do
step 7.

## 2. Check prerequisites

```bash
python3 --version          # 3.10 or newer
git --version
```

Clone the repo if you are not already in it, and install it:

```bash
git clone https://github.com/massivetexts/ocsai && cd ocsai
python3 -m venv .venv && . .venv/bin/activate
pip install -e .
```

Modal path: `pip install modal`. Own-GPU path: `nvidia-smi` must show a GPU with 24 GB or more
for `ocsai2-12B` in fp8 (about 48 GB for bf16), or 48 GB or more for `ocsai2-31B` in fp8 (80 GB for
bf16); then `pip install -e ".[serve]" "vllm>=0.35" redis`. If their GPU is too small for the 31B, say so
and offer the 12B.

## 3a. Modal: account, login, deploy

1. Account: check `modal profile current`. If that fails, ask the person to sign up at
   <https://modal.com/signup> (or sign in) and add a payment method if their plan needs one.
   Then run `modal setup`; it opens a browser for them to approve. Wait for them to confirm.
2. Gated or private Hub repo only: ask them to create an access token at
   <https://huggingface.co/settings/tokens> and store it as a Modal secret themselves, in their
   own terminal: `modal secret create ocsai-hf HF_TOKEN=<their token>`. You then pass
   `OCSAI_HF_SECRET=ocsai-hf`.
   Local weights instead: `modal volume create ocsai2-serving` (if it does not exist) and
   `modal volume put ocsai2-serving <folder> /mymodel`; then use `OCSAI_MODEL=/store/mymodel`.
3. **Explain the cost before deploying**, in these words or similar: "Deploying costs almost
   nothing by itself: a small housekeeping job runs every 5 minutes and comes to about $0.05 a day
   until you stop the app. You pay for the GPU only while a GPU container runs: about $0.96 an
   hour on an L4 with its CPU and memory (check modal.com/pricing). It starts on the first request (1.5-2 minutes), and stops after 5 idle
   minutes. A few test calls cost a few cents." Ask whether they want a different GPU or idle
   window (`OCSAI_GPU`, `OCSAI_SCALEDOWN_S`). Deploy only after they agree.
   For `ocsai2-31B` the numbers differ: an L40S is about $2.60 an hour with CPU and 64 GiB of
   memory, each cold start takes an estimated 3 to 4 minutes, and the first one also downloads
   36 GB of weights. Say that
   instead.
4. Deploy:

   ```bash
   OCSAI_MODEL=<hf id or /store/path> OCSAI_VARIANT=ocsai2-12B [OCSAI_HF_SECRET=ocsai-hf] \
     modal deploy scripts/serving/ocsai2_vllm_modal.py
   # ocsai2-31B: a 48 GB GPU and more host memory for loading
   OCSAI_MODEL=<hf id or /store/path> OCSAI_VARIANT=ocsai2-31B OCSAI_GPU=L40S OCSAI_MEMORY_MB=65536 \
     [OCSAI_HF_SECRET=ocsai-hf] modal deploy scripts/serving/ocsai2_vllm_modal.py
   ```

   The output lists two URLs: `...-scorer-web.modal.run` (scoring) and `...-control.modal.run`
   (status, wake, sleep). Keep them; they are not secret, but they belong to the person, so do
   not post them anywhere public.
5. Proxy auth: both URLs require a Modal proxy-auth token. Ask the person to create one in the
   Modal dashboard (Settings → Proxy Auth Tokens) and to add it themselves, in an editor, to a
   private env file such as `.ocsai2.env` (`chmod 600`, not committed):
   `export OCSAI2_OPEN_KEY=<token id>` and `export OCSAI2_OPEN_SECRET=<token secret>`. Your
   shell calls may not share environment variables, so source that file
   (`. ./.ocsai2.env`) in every client command from here on.

## 3b. Own GPU: run the vLLM server

Your shell calls may not share environment variables, so keep the token in a private env file
that both the server and the client source. Create it once, without printing the token:

```bash
umask 077
T=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
printf 'export OCSAI2_SERVER_TOKEN=%s\nexport OCSAI2_OPEN_TOKEN=%s\nexport OCSAI2_OPEN_URL=http://127.0.0.1:8000\n' "$T" "$T" > .ocsai2.env
chmod 600 .ocsai2.env; unset T
. ./.ocsai2.env && python scripts/serving/ocsai2_vllm_server.py --model <path or hf id> --variant ocsai2-12B --port 8000
```

For the 31B, use `--variant ocsai2-31B` (on a 48 GB or larger GPU).

Source `.ocsai2.env` again before every client command (step 4 onward), and tell the person it
holds the token and must not be committed (this repo's `.gitignore` already lists it). The server binds to 127.0.0.1;
use `--host 0.0.0.0` only if the person needs remote access and has a firewall. A gated Hub repo
needs `huggingface-cli login`, which the person runs themselves. Run the server in the
background or a separate terminal; loading takes a minute or two.

## 4. Point the client at it

Append these to `.ocsai2.env` (URLs and labels are not secret, so you may write them yourself)
and source it before the smoke test:

```bash
export OCSAI2_OPEN_URL=<scorer URL, or http://127.0.0.1:8000>
export OCSAI2_OPEN_CONTROL_URL=<control URL>    # Modal only; optional
export OCSAI2_OPEN_VARIANT=<label>              # what GET /ping reports, e.g. ocsai2-12B or ocsai2-31B
```

The variant label is what `OCSAI_VARIANT` (Modal) or `--variant` (own GPU) set; without it, the
last part of the model id or folder name. The client refuses a server that reports a different label, so scores from
different models are never mixed in its cache.

## 5. Smoke test

Tell the person the first call may take 2 minutes on Modal (cold start). Then, after `. ./.ocsai2.env`:

```python
import pandas as pd
from ocsai.inference import Open_Ocsai2_Scorer

df = pd.DataFrame({"type": ["uses"] * 3, "prompt": ["brick"] * 3,
                   "response": ["build a wall", "a doorstop", "grind it into pigment for cave paintings"]})
out = Open_Ocsai2_Scorer().originality_df(df, model="ocsai2-open", top_probs=5,
                                          score_name="originality")
print(out[["response", "originality", "confidence"]])
```

Expect scores on a 1-5 scale, with "build a wall" near 1 and the last response clearly higher.
If it fails:

- 401 or 403: the proxy-auth token (Modal) or bearer token (vLLM) is not set in this shell.
- `ModelStarting` or a timeout: the model is still loading; on Modal check
  `curl -s -H "Modal-Key: $OCSAI2_OPEN_KEY" -H "Modal-Secret: $OCSAI2_OPEN_SECRET" "$OCSAI2_OPEN_CONTROL_URL/status"`
  and the logs with `modal app logs ocsai2-serve`.
- Variant mismatch: set `OCSAI2_OPEN_VARIANT` to the label `/ping` reports.

## 6. Hand over

Tell the person, briefly:

- Where the credentials live (their shell profile or `.env`), and that they should not commit them.
- How to use it: `top_probs=5` gives weighted@5 with a confidence (as openscoring.du.edu reports);
  `top_probs=0` gives the most likely score.
- Modal: the GPU scales to zero by itself. A deployed app still costs about $0.05 a day for its
  housekeeping job; `modal app stop ocsai2-serve` ends that too (deploy again to bring it back).
- Own GPU: stop the server process when done.

## 7. Real-time scoring (only if someone waits on each score)

The human guide's section "Real-time scoring without the power-up wait" has the full table. Walk
the person through this choice:

1. **How often, and for how long?** One session at a known time, fixed lab hours, or any hour of
   any day.
2. **State the cost for their case and get a yes.** Per warm hour: about $0.96 for `ocsai2-12B`
   on an L4, about $2.60 for `ocsai2-31B` on an L40S (Modal list prices of 2026-12-24; check
   modal.com/pricing). A 3-hour session is about $2.90 or $7.80. Weekdays 08:00-18:00 is about
   $210 or $565 a month. Always on is about $705 or $1,895 a month.
3. **Set it up:**
   - One session: a few minutes before it starts, with `.ocsai2.env` sourced,
     `curl -s -X POST -H "Modal-Key: $OCSAI2_OPEN_KEY" -H "Modal-Secret: $OCSAI2_OPEN_SECRET" -H 'Content-Type: application/json' -d '{"minutes": 120}' "$OCSAI2_OPEN_CONTROL_URL/wake"`.
     At most 180 minutes a call; call again to extend. It returns to zero by itself; `POST /sleep`
     ends it early. Then poll `GET /status` until `"state": "ready"` (do not loop for longer than
     10 minutes) and run the smoke test once so the first participant does not pay the load.
   - Fixed hours: redeploy with `OCSAI_WARM_CRON="0 8 * * 1-5|0 18 * * 1-5"` (their hours;
     `OCSAI_WARM_TZ` for the timezone). Do not also use `/wake` on that app.
   - Gaps between participants: redeploy with `OCSAI_SCALEDOWN_S=3600`.
   - Any hour: `OCSAI_WARM_CRON="0 0 * * *|55 23 * * *"`, with the caveats in the human guide.
     At that cost, ask whether a GPU of their own would be cheaper.
   - Own GPU: nothing to do. The server is warm while the process runs.
4. **Several participants at once:** one container scores one request at a time. Raise
   `OCSAI_MAX_CONTAINERS` if they expect overlap, and say that the extra containers start cold.
5. **Tell them how to turn it off,** and check it is off when the study ends: `/status` shows
   `"warm_until": null`, or the warm schedule is removed by a redeploy without `OCSAI_WARM_CRON`.

Two alternatives to mention when they fit:

- An occasional session on openscoring.du.edu itself: an API-key holder can call
  `POST https://openscoring.du.edu/llm/wake` with `minutes` (default 15, at most 180) a few minutes
  ahead. The site caps wake windows at 8 hours a day across all users, so it is not for long
  studies. A request that arrives while the model starts gets a 503 with `"status": "powering_up"`
  and a `Retry-After` header: wait and retry.
- English Alternate Uses only: <https://openscoring.du.edu/ocsai/local> scores in the browser at
  once with small Ocsai 1 models. A different, smaller model; do not mix its scores with Ocsai 2.
