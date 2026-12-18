"""Score with an open Ocsai 2 model on a self-hosted server (Modal or your own GPU), through the
same `Base_Scorer` path as the GPT-4.1 Ocsai 2 models: `Ocsai2_Prompter` prompts, the same
cache, and the same `originality` / `confidence` columns.

    from ocsai.inference import Open_Ocsai2_Scorer
    scorer = Open_Ocsai2_Scorer()          # URL and auth from OCSAI2_OPEN_* env vars
    scorer.originality_df(df, model="ocsai2-open", top_probs=5)   # weighted@5, as OCS asks

`model_dict` maps the names you call with to model ids of the form `open:<variant>`, where
<variant> is the label the server reports (e.g. `open:gemma4_12b/fp8`). The id is what the cache
keys on, so open-model scores never mix with GPT scores or with another open model's. A server
that reports a different variant than the id names is refused.

What comes back, on Ocsai 2's 1.0-5.0 scale (the GPT models' tokens "10"-"50" divided by 10):

- `top_probs=0`: the most likely candidate (top-1), no confidence: as a GPT call without
  logprobs.
- `top_probs>0` (OCS's `logprob_scoring`): weighted@5 over the five most likely candidates
  "1.0"-"5.0", with their summed probability as the confidence: as OCS reads the GPT models'
  top-5 token log-probabilities. (The open models write "4.3" as three tokens, so the server
  scores all 41 candidates; see `ocsai/serving/readout.py`.)

Weighted and confidence scoring work as for the GPT models, through the same code
(`Base_Prompter.probability_scores`): the server's top-5 candidates become GPT-style tokens
("4.3" -> "43"). So `score(..., top_probs=5, progressive_weighted=True)` gives the confidence
papers' `score_n` / `confidence_n` for n = 2-5, with `score_5` / `confidence_5` equal to the
server's own `score_5` / `confidence_5`; `top_probs` above 5 is capped at 5 (`max_logprobs`).

The open model gives more than GPT's top-k: a log-probability for every one of the 41
candidates. `candidate_distribution_df` returns that full distribution per response.
"""

from __future__ import annotations

import asyncio
import math

from ..llm_interface.open_ocsai2 import OpenOcsai2Client, to_standard_response
from ..prompter import Ocsai2_Prompter
from .base_scorer import Base_Scorer

OPEN_PREFIX = "open:"


class Open_Ocsai2_Scorer(Base_Scorer):

    DEFAULT_PROMPTER = Ocsai2_Prompter
    max_logprobs = 5          # weighted@5 is what the server returns candidates for
    max_async_processes = 1   # one request at a time: a parallel one would start a second GPU

    def __init__(self, *args, client: OpenOcsai2Client | None = None,
                 client_kwargs: dict | None = None, model_dict: dict | None = None, **kwargs):
        self._client = client
        self._client_kwargs = client_kwargs or {}
        if not model_dict:
            import os
            variant = os.environ.get("OCSAI2_OPEN_VARIANT", "gemma4_12b/fp8")
            model_dict = {"ocsai2-open": OPEN_PREFIX + variant}
        for name, mid in model_dict.items():
            if not str(mid).startswith(OPEN_PREFIX):
                raise ValueError(f"Model id for {name!r} must look like 'open:<variant>', got {mid!r}")
        kwargs.setdefault("prompter", Ocsai2_Prompter())
        super().__init__(*args, model_dict=model_dict, **kwargs)

    def _make_client(self):
        return None  # no OpenAI client: calls go to the open server

    @property
    def open_client(self) -> OpenOcsai2Client:
        if self._client is None:
            self._client = OpenOcsai2Client(logger=self.logger, **self._client_kwargs)
        return self._client

    def _score_llm(self, gptprompt, model_id: str, top_probs: int = 0):
        prompts = [gptprompt] if isinstance(gptprompt, str) else list(gptprompt)
        variant = model_id[len(OPEN_PREFIX):] if model_id.startswith(OPEN_PREFIX) else model_id
        client = self.open_client
        if client.expected_variant is None:
            client.expected_variant = variant
        elif client.expected_variant != variant:
            raise ValueError(f"This scorer's server serves {client.expected_variant!r}, not {variant!r}.")
        rows = [{"system": self.prompter.sys_msg_text, "user": p} for p in prompts]
        scores = client.score_rows(rows)
        logprobs = self._verify_logprobs(top_probs) is not None
        return [[to_standard_response(s, logprobs)] for s in scores]

    async def _score_llm_async(self, gptprompt, model_id: str, top_probs: int = 0):
        # one batched request per call, off the event loop
        return await asyncio.to_thread(self._score_llm, gptprompt, model_id, top_probs)

    def candidate_distribution_df(self, dataframe, model: str = "first",
                                  prompt_col: str | None = "prompt", response_col: str = "response",
                                  question_col: str | None = "question", type_col: str | None = "type",
                                  language_col: str | None = "language", prefix: str = "lp_"):
        """The full distribution: for each row, the log-probability of every candidate score
        "1.0" ... "5.0" (41 columns, `lp_1.0` ... `lp_5.0`), plus `score_5`, `confidence_5`,
        `top` and `top_confidence` (defined as in GPT logprob scoring). GPT's API returns at
        most the 20 most likely tokens; the open model scores all 41 candidates, so this is
        the whole distribution, not a truncated one. Not cached; returns a new DataFrame with
        the input's index. Column names as in `originality_df`."""
        import pandas as pd

        def col(name, default):
            if name and name in dataframe.columns:
                return [None if (isinstance(v, float) and math.isnan(v)) else v for v in dataframe[name]]
            return [default] * len(dataframe)

        prompts, questions = col(prompt_col, None), col(question_col, None)
        types, langs = col(type_col, "uses"), col(language_col, "eng")
        responses = [str(r).strip() for r in dataframe[response_col]]
        texts = [self.prompter.craft_prompt(p, r, question=q, task_type=t, language=lang)
                 for p, r, q, t, lang in zip(prompts, responses, questions, types, langs)]
        model_id = self._select_model_id(model)
        variant = model_id[len(OPEN_PREFIX):]
        client = self.open_client
        if client.expected_variant is None:
            client.expected_variant = variant
        elif client.expected_variant != variant:
            raise ValueError(f"This scorer's server serves {client.expected_variant!r}, not {variant!r}.")
        rows = [{"system": self.prompter.sys_msg_text, "user": t} for t in texts]
        scores = client.score_rows(rows, all_candidates=True)
        out = []
        for sc in scores:
            rec = {k: sc.get(k) for k in ("score_5", "confidence_5", "top", "top_confidence")}
            rec.update({f"{prefix}{c}": float(lp) for c, lp in sc["candidates"]})
            out.append(rec)
        return pd.DataFrame(out, index=dataframe.index)
