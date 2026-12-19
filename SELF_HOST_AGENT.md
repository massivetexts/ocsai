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
  call, a `/wake`).
- Ask the person only for what you cannot do: signing up, logging in through a browser, adding
  a payment method, choosing a GPU or budget, and supplying model weights they have access to.
- This repo does not include or publish model weights. Do not upload weights anywhere public.
- Leave the server scaled to zero when you finish (Modal does this on its own after the idle
  window; do not start polling loops or keep-warm jobs).

## 1. Choose where it runs

Ask one question: **Modal (cloud GPU, pay per second, nothing to install on a GPU machine) or
their own NVIDIA GPU?** If they are unsure, recommend Modal. Also ask which weights to serve:
a Hugging Face repo id they can read, or a local folder. Note whether the repo is gated or private.

Then which model. "Ocsai 2" is the training method; the models are named for it and their base
model's size:

- `ocsai2-12B` (Gemma 4 12B, fp8 about 15 GB): runs on a 24 GB GPU. The same model
  openscoring.du.edu serves. Recommend it unless they ask for the larger one.
- `ocsai2-31B` (Gemma 4 31B, fp8 about 33 GB): needs a 48 GB or larger GPU (L40S 48 GB, A100 80 GB,
  H100). openscoring.du.edu does not serve it. Speed is an estimate, not measured: very roughly 7
  to 10 rows/s on an L40S, 20 to 30 on an H100, with 3 to 4 minute cold starts on Modal.

**The weights are not published yet (link pending).** If the person has no weights, tell them so
plainly and stop: there is nothing to serve until the release. Once it is out, its Hugging Face
repo id goes where these steps say `<hf id>`. Use the model's name as the variant label
throughout (`OCSAI_VARIANT`, `--variant`, `OCSAI2_OPEN_VARIANT`).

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
bf16); then `pip install -e ".[serve]" "vllm>=0.35"`. If their GPU is too small for the 31B, say so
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
3. **Explain the cost before deploying**, in these words or similar: "Deploying costs nothing by
   itself. You pay only while a GPU container runs: about $0.80 an hour on an L4 (check
   modal.com/pricing). It starts on the first request (1.5-2 minutes), and stops after 5 idle
   minutes. A few test calls cost a few cents." Ask whether they want a different GPU or idle
   window (`OCSAI_GPU`, `OCSAI_SCALEDOWN_S`). Deploy only after they agree.
   For `ocsai2-31B` the numbers differ: an L40S is about $2.20 an hour with CPU and memory, each
   cold start takes 3 to 4 minutes, and the first one also downloads 33 GB of weights. Say that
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
- Modal: it scales to zero by itself. To stop it entirely, run `modal app stop ocsai2-serve`.
  To keep it warm for a session, run `POST $OCSAI2_OPEN_CONTROL_URL/wake` with
  `{"minutes": 60}` (it bills for that hour and then returns to zero on its own).
- Own GPU: stop the server process when done.
