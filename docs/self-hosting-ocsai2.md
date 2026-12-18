# Self-hosting the open Ocsai 2 model

**Using a coding agent (Claude Code, Codex, Cursor…)?** Give it this link and it will talk you
through setup: [`SELF_HOST_AGENT.md`](../SELF_HOST_AGENT.md).

You need the model weights: a folder on disk or a Hugging Face repo id you can read. This repo
does not ship or publish weights. Two ways to serve them, with the same HTTP interface:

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
- **Cost:** you pay Modal only while a GPU container runs: about $0.80 per hour for an L4
  (check [modal.com/pricing](https://modal.com/pricing)), plus a 1.5-2 minute cold start after
  each idle period. Nothing bills while idle.
- **Auth:** both endpoints require Modal proxy auth. Create a token in the Modal dashboard
  (Settings → Proxy Auth Tokens) and give it to the client as `OCSAI2_OPEN_KEY` /
  `OCSAI2_OPEN_SECRET`.
- Stop it any time: `modal app stop ocsai2-serve`.

## B. Your own GPU with vLLM

An NVIDIA GPU with 24 GB or more for the fp8 model (L4, A10, RTX 3090/4090); bf16 needs about 48 GB.

```bash
pip install -e ".[serve]" "vllm>=0.35"
export OCSAI2_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python scripts/serving/ocsai2_vllm_server.py --model <path or hf id> --port 8000
```

It listens on 127.0.0.1 by default. Use `--host 0.0.0.0` only behind a firewall and with a token.

## Point the client at it

```bash
export OCSAI2_OPEN_URL=https://<workspace>--ocsai2-serve-scorer-web.modal.run   # or http://127.0.0.1:8000
export OCSAI2_OPEN_CONTROL_URL=https://<workspace>--ocsai2-serve-control.modal.run  # Modal only, optional
export OCSAI2_OPEN_KEY=… OCSAI2_OPEN_SECRET=…    # Modal proxy-auth token
# or: export OCSAI2_OPEN_TOKEN=…                 # the vLLM server's OCSAI2_SERVER_TOKEN
export OCSAI2_OPEN_VARIANT=<model>               # the label the server reports (GET /ping)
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
