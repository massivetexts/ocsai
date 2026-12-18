"""The open Ocsai 2 readout on an inference engine (vLLM): the same 41-candidate weighted@5 as
`ocsai.train.open_sft.score_examples`, which scored the paper's test set.

Why not "top-5 logprobs": the open models write the score as "4.3", three tokens (integer, ".",
tenth). Weighted@5 is the top five of the 41 candidates "1.0" ... "5.0", each scored by teacher
forcing, not the top five of one generated token. (The GPT-4.1 Ocsai 2 models write one token,
"10" to "50", so there the two are the same thing.)

So each response becomes five engine requests, the prompt plus "1." ... "5.", as in
`open_sft._factored_logps`:

- log P(I) and log P("." | I) are the prompt-token log-probabilities of the last two tokens;
- log P(T | I ".") for T = 0-9 are the log-probabilities of the ten digit tokens at the next
  (generated) position, asked for by token id, so no top-k cut can drop one.

log P("I.T") = log P(I) + log P("." | I) + log P(T | I "."), and `open_sft._summarise` turns the
41 values into `weighted5` and the other columns. A prompt whose candidates do not tokenize as
prompt + [digit, ".", digit] is scored per candidate: 41 requests, each the prompt plus the
whole candidate, summing the candidate tokens' prompt log-probabilities.

This module does not import vLLM. The engine is a callable taking a list of `Request`s and
returning, for each, an object shaped like vLLM's `RequestOutput`: `.prompt_logprobs` (a list
per prompt token of {token_id: Logprob-or-float} or None) and `.outputs[0].logprobs[0]` (a
{token_id: Logprob-or-float} for the first generated position).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ocsai.train.open_sft import CANDIDATES, _summarise

CAND_TEXT = [f"{c:.1f}" for c in CANDIDATES]


@dataclass
class Request:
    """One engine request: score `token_ids` as a prompt. `score_from` is the first prompt
    position whose log-probability is needed (earlier ones may be skipped); `next_token_ids`
    are the token ids whose log-probabilities are wanted at the first generated position
    (empty: none needed)."""
    token_ids: list[int]
    score_from: int
    next_token_ids: list[int] = field(default_factory=list)


def _lp(x) -> float:
    return float(getattr(x, "logprob", x))


def render_prompts(tok, messages_list: list[list[dict]], chat_template_kwargs: dict | None = None) -> list[str]:
    """The prompt strings `score_examples` builds: the chat template with the generation prompt,
    without the assistant's answer if a row has one."""
    out = []
    for msgs in messages_list:
        prompt_msgs = msgs[:-1] if msgs[-1]["role"] == "assistant" else msgs
        out.append(tok.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True,
                                           **(chat_template_kwargs or {})))
    return out


class Readout:
    """Builds the engine requests for a batch of prompts and turns the outputs into scores."""

    def __init__(self, tok):
        self.tok = tok
        self.digits = [tok.convert_tokens_to_ids(str(i)) for i in range(10)]
        dot = tok(".", add_special_tokens=False)["input_ids"]
        self.dot = dot[0] if len(dot) == 1 else None

    def plan(self, prompts: list[str]) -> list[dict]:
        """Per prompt: {"factored": bool, "p_ids": [...], ...} and its requests."""
        tok, digits, dot = self.tok, self.digits, self.dot
        p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
        plans = []
        for i, prompt in enumerate(prompts):
            n = len(p_ids[i])
            full = tok([prompt + ct for ct in CAND_TEXT], add_special_tokens=False)["input_ids"]
            ok = dot is not None and all(
                f[:n] == p_ids[i] and f[n:] == [digits[int(ct[0])], dot, digits[int(ct[2])]]
                for f, ct in zip(full, CAND_TEXT))
            if ok:
                reqs = [Request(p_ids[i] + [digits[d], dot], score_from=n, next_token_ids=list(digits))
                        for d in range(1, 6)]
                plans.append({"factored": True, "n": n, "requests": reqs})
            else:
                reqs, spans = [], []
                for f in full:
                    k = n
                    while k > 0 and f[:k] != p_ids[i][:k]:
                        k -= 1
                    reqs.append(Request(f, score_from=k))
                    spans.append(k)
                plans.append({"factored": False, "n": n, "requests": reqs, "spans": spans})
        return plans

    def logps(self, plan: dict, outputs: list) -> list[float]:
        """The 41 candidates' log-probabilities from one prompt's outputs (in request order)."""
        if plan["factored"]:
            n, terms = plan["n"], {}
            for digit, (req, out) in enumerate(zip(plan["requests"], outputs), start=1):
                pl = out.prompt_logprobs
                a = _lp(pl[n][req.token_ids[n]])
                d = _lp(pl[n + 1][req.token_ids[n + 1]])
                nxt = out.outputs[0].logprobs[0]
                terms[digit] = (a, d, [_lp(nxt[t]) for t in self.digits])
            return [terms[int(ct[0])][0] + terms[int(ct[0])][1] + terms[int(ct[0])][2][int(ct[2])]
                    for ct in CAND_TEXT]
        lps = []
        for req, out, k in zip(plan["requests"], outputs, plan["spans"]):
            pl = out.prompt_logprobs
            lps.append(sum(_lp(pl[t][req.token_ids[t]]) for t in range(k, len(req.token_ids))))
        return lps

    def score(self, engine, prompts: list[str], chunk_rows: int = 0) -> list[dict]:
        """Score prompt strings with `engine(list[Request]) -> outputs`; one dict per prompt
        (`score_row`: weighted@5 as `weighted5` / `score_5`, its GPT-style confidence
        `confidence_5`, top-1, `top5` and all 41 `candidates`). `chunk_rows` > 0 sends the requests
        of that many prompts per engine call (so a prefix warm-up stays in the KV cache)."""
        plans = self.plan(prompts)
        flat = [r for p in plans for r in p["requests"]]
        if chunk_rows > 0:
            outs = []
            for b in range(0, len(plans), chunk_rows):
                outs.extend(engine([r for p in plans[b:b + chunk_rows] for r in p["requests"]]))
        else:
            outs = engine(flat)
        res, k = [], 0
        for p in plans:
            m = len(p["requests"])
            lps = self.logps(p, outs[k:k + m])
            row = score_row(lps)
            row["readout"] = "factored" if p["factored"] else "per_candidate"
            res.append(row)
            k += m
        return res


def score_row(lps: list[float]) -> dict:
    """One response's scores from its 41 candidate log-probabilities (`CAND_TEXT` order).

    The paper eval's columns (`open_sft._summarise`, unchanged):

    - `weighted5`: weighted@5, the probability-weighted mean of the five most likely candidates;
    - `weighted`: the probability-weighted mean of all 41;
    - `top`: the most likely candidate (top-1);
    - `confidence`: the top candidate's probability *normalised over the 41 candidates*. This is
      not the GPT logprob `confidence` (see `confidence_5` and `top_confidence`);
    - `top5_mass`, `candidate_mass`: the absolute probability of the top five, and of all 41.

    The same quantities under the names and definitions of ocsai-py's GPT logprob scoring
    (`Base_Prompter.probability_scores`, the `score_n` / `confidence_n` of the confidence
    papers, OCS's `logprob_scoring`):

    - `score_5`: weighted@5 (= `weighted5`);
    - `confidence_5`: the summed *absolute* probability of the five candidates it averages
      (= `top5_mass`), the confidence a GPT-4.1 Ocsai 2 call reports for weighted scoring;
    - `top_confidence`: the top candidate's absolute probability, as a GPT call reports for top-1.

    Plus `top5` (`top_candidates`), from which a GPT-style client rebuilds all of the above, and
    `candidates`: all 41 as `[candidate, log-probability]` in order "1.0" ... "5.0", the full
    distribution (GPT's API gives at most the top 20 tokens). The HTTP server drops `candidates`
    unless the request asks for it (`"all_candidates": true`)."""
    import math

    row = _summarise(lps)
    row["score_5"] = row["weighted5"]
    row["confidence_5"] = row["top5_mass"]
    row["top_confidence"] = float(math.exp(max(lps)))
    row["top5"] = top_candidates(lps)
    row["candidates"] = [[CAND_TEXT[i], float(lp)] for i, lp in enumerate(lps)]
    return row


def top_candidates(lps: list[float], k: int = 5) -> list[list]:
    """The `k` most likely candidates as [candidate text, log-probability], most likely first:
    the same five that `_summarise` averages for `weighted5`. A client can rebuild weighted@5
    (sum p c / sum p), top-1 and the top-5 mass from them, in the way OCS reads the GPT models'
    top-5 token log-probabilities ("4.3" is the GPT models' token "43")."""
    order = sorted(range(len(lps)), key=lambda i: -lps[i])[:k]
    return [[CAND_TEXT[i], float(lps[i])] for i in order]


def vllm_engine(llm, sampling_params_cls, warm_prefix: bool = False):
    """An engine callable over a vLLM `LLM`: prompt log-probabilities from `score_from - 1`
    (row r predicts token r + 1) and the requested next-token ids.

    `warm_prefix`: first run each distinct shared prompt once (one token, no log-probabilities),
    so the five requests of a response read its prefix from the cache instead of all five
    computing it in the same step. Off by default: on Gemma 4 12B fp8 / L4 (2026-12-18) it was
    slower, 5.5 against 6.4 rows/s."""
    from vllm.inputs import TokensPrompt

    def run(reqs: list[Request]):
        if warm_prefix:
            prefixes = list(dict.fromkeys(tuple(r.token_ids[:r.score_from]) for r in reqs if r.score_from > 1))
            if prefixes:
                llm.generate([TokensPrompt(prompt_token_ids=list(p)) for p in prefixes],
                             sampling_params_cls(max_tokens=1, temperature=0.0, detokenize=False),
                             use_tqdm=False)
        params = []
        for r in reqs:
            kw = dict(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
            if r.next_token_ids:
                kw["logprob_token_ids"] = r.next_token_ids
            try:
                sp = sampling_params_cls(**kw, prompt_logprob_start=max(0, r.score_from - 1),
                                         skip_reading_prefix_cache=False)
            except TypeError:  # an older vLLM without prompt_logprob_start
                sp = sampling_params_cls(**kw)
            params.append(sp)
        return llm.generate([TokensPrompt(prompt_token_ids=r.token_ids) for r in reqs], params,
                            use_tqdm=False)
    return run
