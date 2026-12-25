"""Write the model cards and NOTICE files for the Ocsai 2 Hugging Face repos.
Numbers: r and RMSE recomputed from ocsai-py data/results/ocsai2_lg_<run>_eval_weighted5.csv
(corrected Silvia targets); per-language from the paper repo's figures/rmse_audit_by_language.csv."""
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
GUIDE = "https://github.com/massivetexts/ocsai/blob/main/docs/self-hosting-ocsai2.md"
REPO = "https://github.com/massivetexts/ocsai"
ORG = "massivetexts"

M = {
 "ocsai2-31B": dict(
    title="Ocsai 2 (Gemma 4 31B)", base="google/gemma-4-31B-it", base_name="Gemma 4 31B",
    base_rev="842da3794eaa0b77d5f08bae87a17459d91ff475", owner="Google DeepMind", split="paper",
    run="appb-g31-20261218/gemma4_31b_lora64", ckpt="best validation loss, step 9,500 of 19,452",
    lr="3e-5", gpu="H200", adapter_sha="fc0c463a031b1c664d1720a386ec80655352ca9c105a6e7b9505e0654c1acf46",
    r=".836", rmse="0.446", r1=".814", rmse1="0.483", fp8_gb="36", gpu_need="48 GB or more (L40S, A100 80 GB, H100)",
    langs="Arabic (*r* = .40, RMSE 0.95, *n* = 113), Spanish (.63, 0.46, *n* = 91), Italian (.73, 0.52, *n* = 1,229) and Hebrew (.74, 0.67, *n* = 123)",
    eng="English: *r* = .860, RMSE 0.439 (*n* = 5,701)", site=False, tkw='{"enable_thinking": false}'),
 "ocsai2-12B-paper": dict(
    title="Ocsai 2 (Gemma 4 12B), paper split", base="google/gemma-4-12B-it", base_name="Gemma 4 12B",
    base_rev="43c9d014b231474fa7212dbb48a762566c2b255d", owner="Google DeepMind", split="paper",
    run="appb-20261217/gemma4_12b_lora64", ckpt="best validation loss, step 9,500 of 19,452",
    lr="5e-5", gpu="H100", adapter_sha="6ba9159e3475ff2c07e3c17779500add8d1de2dab7ea59f6fb38b488a6f71931",
    r=".815", rmse="0.474", r1=".787", rmse1="0.521", fp8_gb="15", gpu_need="24 GB or more (L4, A10, RTX 3090/4090)",
    langs="Arabic (*r* = .44, RMSE 0.93, *n* = 113), Spanish (.59, 0.50, *n* = 91), Hebrew (.65, 0.76, *n* = 123) and Italian (.68, 0.55, *n* = 1,229)",
    eng="English: *r* = .849, RMSE 0.458 (*n* = 5,701)", site="ocsai2-12B-paper", tkw='{"enable_thinking": false}'),
 "ocsai2-12B": dict(
    title="Ocsai 2 (Gemma 4 12B)", base="google/gemma-4-12B-it", base_name="Gemma 4 12B",
    base_rev="43c9d014b231474fa7212dbb48a762566c2b255d", owner="Google DeepMind", split="all",
    run="all-g12b-lr3e5-20261218/gemma4_12b_lora64_all", ckpt="final weights, step 10,674 (the run was set to stop there)",
    lr="3e-5", gpu="H100", adapter_sha="52b0ec270026c35de6faa7ff527c6e8595e26f5ffc7607f9d8ac866fc009ad09",
    r=".815", rmse="0.474", r1=".787", rmse1="0.521", fp8_gb="15", gpu_need="24 GB or more (L4, A10, RTX 3090/4090)",
    langs="Arabic (*r* = .44, RMSE 0.93, *n* = 113), Spanish (.59, 0.50, *n* = 91), Hebrew (.65, 0.76, *n* = 123) and Italian (.68, 0.55, *n* = 1,229)",
    eng="English: *r* = .849, RMSE 0.458 (*n* = 5,701)", site="ocsai2-12B", tkw='{"enable_thinking": false}'),
 "ocsai2-qwen-9B-paper": dict(
    title="Ocsai 2 (Qwen 3.5 9B), paper split", base="Qwen/Qwen3.5-9B", base_name="Qwen 3.5 9B",
    base_rev="c202236235762e1c871ad0ccb60c8ee5ba337b9a", owner="Alibaba Cloud", split="paper",
    run="appb-20261217/qwen35_9b_lora64", ckpt="best validation loss, step 8,000 of 19,452",
    lr="1e-4", gpu="H100", adapter_sha="b0b81810b4c2173e5394b7cafa4f607914d91d092a53f213d3e68f640b8c5a9a",
    r=".801", rmse="0.486", r1=".766", rmse1="0.539", fp8_gb="11", gpu_need="24 GB or more (L4, A10, RTX 3090/4090)",
    langs="Arabic (*r* = .35, RMSE 0.97, *n* = 113), Spanish (.63, 0.47, *n* = 91), Hebrew (.63, 0.79, *n* = 123) and Italian (.65, 0.57, *n* = 1,229)",
    eng="English: *r* = .841, RMSE 0.467 (*n* = 5,701)", site=False, tkw='{"enable_thinking": false}'),
}

DATA = """The training data are human originality ratings from earlier divergent-thinking studies (Acar et al., 2024; Beaty et al., 2018; Beaty & Silvia, 2012; DiStefano et al., 2024; Dumas et al., 2020; Hass, 2017; Hass et al., 2018; Hofelich Mohr et al., 2016; Patterson et al., 2023; Silvia et al., 2008, 2009, 2017; Yang et al., 2023): 101,063 unique responses in eleven languages (English, Spanish, French, German, Italian, Dutch, Polish, Russian, Arabic, Chinese and Hebrew), each source rescaled to 1 to 5. Only the Alternate Uses Task is multilingual; the other four task types are English only. Ocsai 2 is cross-lingual: responses are machine-translated, responses that express the same idea are clustered across languages, and each cluster gets one score, so the same idea scores the same in any language. Each cluster contributes original-language and translated rows."""

def results(m, kind):
    twin = m["split"] == "all"
    head = ("This model was trained on all of the data, including the test set, so it has **no held-out result of its own**. "
            f"The numbers below are from its paper-split twin, [`{ORG}/ocsai2-12B-paper`](https://huggingface.co/{ORG}/ocsai2-12B-paper): "
            "the same base model and method, trained on the training split only (at learning rate 5e-5, where this model used 3e-5). "
            "Read them as an estimate for this model, not a measurement of it.\n\n") if twin else ""
    who = "Paper-split twin" if twin else "This model"
    return head + f"""Pearson *r* with human ratings and RMSE on the 1 to 5 scale, on the 14,486-response test set. **One training run, one seed.**

| {who}, 14,486 test responses | *r* | RMSE |
|---|---:|---:|
| weighted@5 (the reported score) | {m['r']} | {m['rmse']} |
| top-1 (most likely score) | {m['r1']} | {m['rmse1']} |

For reference, the GPT-4.1-mini Ocsai 2 fine-tune scored *r* = .824, RMSE 0.461 (weighted@5) on the same responses. These numbers were measured with the LoRA adapter on the bf16 base model in transformers.{' The merged fp8 copy in this repository scores the same responses slightly differently row by row (see Provenance) with no measured loss of agreement with human ratings.' if kind == 'fp8' else ''}"""

def weak(m):
    twin = " (figures from the paper-split twin)" if m["split"] == "all" else ""
    unseen = ("There this model was roughly level with the GPT-4.1-mini version of Ocsai 2." if m["base_name"] == "Gemma 4 31B" else
              "There Ocsai 2 (Gemma 4 31B) was roughly level with the GPT-4.1-mini version of Ocsai 2; this model has no separate result reported on those tasks.")
    return f"""- **Languages with little original-language training data.** Agreement is lower where few responses were collected in the language itself{twin}: {m['langs']}. {m['eng']}. The small test sets make these estimates wide.
- **Unseen tasks.** On task types that were not in training, agreement is lower than on the trained tasks. {unseen} Check agreement with human ratings on your own task before relying on the scores.
- **One run.** Each model was trained once; no seed-to-seed spread has been measured.
- Scores estimate human originality judgments. They are not a measure of a person."""

PROMPT = '''Two chat messages, rendered with the tokenizer's chat template with `enable_thinking=False`:

```
system: You are a creativity judge, scoring tests of originality.
user:   TASK: uses
        PROMPT: brick
        RESPONSE: `a doorstop`
```

The user message is built by [`Ocsai2_Prompter`](https://github.com/massivetexts/ocsai/blob/main/ocsai/prompter/ocsai2_prompter.py). Its lines, in order, each optional except the last: `ACTION: TAG THE ORIGINALITY OF A RESPONSE TO A CREATIVITY TEST.`, `TASK: <task type>`, `PROMPT: <item>`, `TASK QUESTION: <full question>`, `LANGUAGE: <three-letter code>`, then ``RESPONSE: `<response>` `` (in backticks). Training dropped the optional lines at random, so the model accepts any subset. Give `TASK` or `TASK QUESTION` at least.

**The readout.** The model answers with a score from `1.0` to `5.0` in tenths, which is three tokens (digit, `.`, digit). Do not generate and parse. Score all 41 candidates `1.0` ... `5.0` by their log-probability after the prompt, then:

- **weighted@5** (the reported score): the probability-weighted mean of the five most likely candidates, `sum(p_i * c_i) / sum(p_i)`;
- **confidence**: the summed absolute probability of those five candidates (`top5_mass`, `confidence_5`);
- **top-1**: the most likely candidate.

Because the score is three tokens, the five most likely next tokens are not the five most likely scores. The code below does this exactly as the evaluation did.'''

def code_lora(name, m):
    return f'''```python
# git clone {REPO} && cd ocsai && pip install -e ".[train]" peft
import torch
from peft import PeftModel
from ocsai.train.open_sft import load_model, score_examples

tok, base, _ = load_model("{m['base']}", dtype=torch.bfloat16, attn_implementation="sdpa")
model = PeftModel.from_pretrained(base, "{ORG}/{name}-lora")

msgs = [[{{"role": "system", "content": "You are a creativity judge, scoring tests of originality."}},
         {{"role": "user", "content": "TASK: uses\\nPROMPT: brick\\nRESPONSE: `a doorstop`"}}]]
out = score_examples(model, tok, "cuda", msgs, readout="factored",
                     chat_template_kwargs={{"enable_thinking": False}})
print(out[["weighted5", "top5_mass", "top"]])   # weighted@5, its confidence, top-1
```'''

# The load test of 2026-12-25: GPU, r and RMSE against the saved fp8 scores (500 rows).
LOADTEST = {"ocsai2-12B": ("L4 (24 GB)", ".999999", "0.001"), "ocsai2-12B-paper": ("L4 (24 GB)", ".99997", "0.005"),
            "ocsai2-qwen-9B-paper": ("L4 (24 GB)", ".9995", "0.022"), "ocsai2-31B": ("L40S (48 GB)", ".9990", "0.031")}

def code_fp8(name, m):
    return f'''```bash
git clone {REPO} && cd ocsai
pip install -e ".[serve]" "vllm>=0.35" redis
export OCSAI2_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python scripts/serving/ocsai2_vllm_server.py --model {ORG}/{name} --variant {name} --port 8000
```

```python
import os, pandas as pd
from ocsai.inference import Open_Ocsai2_Scorer

os.environ.update(OCSAI2_OPEN_URL="http://127.0.0.1:8000", OCSAI2_OPEN_VARIANT="{name}",
                  OCSAI2_OPEN_TOKEN=os.environ["OCSAI2_SERVER_TOKEN"])
df = pd.DataFrame({{"type": ["uses"], "prompt": ["brick"], "response": ["a doorstop"]}})
out = Open_Ocsai2_Scorer().originality_df(df, model="ocsai2-open", top_probs=5, score_name="originality")
print(out[["response", "originality", "confidence"]])   # weighted@5 and its confidence
```

The server reads `serving_info.json` in this repository for the chat template setting. Over plain HTTP, `POST /score` with `{{"rows": [{{"system": ..., "user": ...}}]}}` returns `score_5`, `confidence_5`, `top` and the five candidates behind them.

**Tested versions.** The reference scores for this repository were made with vLLM 0.35.0. On 2026-12-25 the code above was run as written from this repository with vLLM 0.36.0 (torch 2.14.0, transformers 5.27.1) on one {LOADTEST[name][0]}: over 500 test rows its weighted@5 scores matched the saved vLLM 0.35.0 scores at r = {LOADTEST[name][1]}, RMSE = {LOADTEST[name][2]}.'''

def licence(m, kind):
    if m["owner"] == "Google DeepMind":
        base = (f"The base model, [`{m['base']}`](https://huggingface.co/{m['base']}), is released by Google DeepMind under the Apache License 2.0. "
                "Its model card gives the licence as Apache 2.0 and links to the [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license), which is the Apache 2.0 text (the link now redirects to gemma.ai). "
                "The older Gemma Terms of Use say they cover earlier Gemma models and point to that page for Gemma 4. "
                "The base repository has no NOTICE file. (Read 2026-12-24.)")
    else:
        base = (f"The base model, [`{m['base']}`](https://huggingface.co/{m['base']}), is released under the Apache License 2.0 "
                f"([LICENSE](https://huggingface.co/{m['base']}/blob/main/LICENSE), copyright 2026 Alibaba Cloud). The base repository has no NOTICE file. (Read 2026-12-24.)")
    what = ("a LoRA adapter trained on the base model; it holds no base weights" if kind == "lora" else
            "a modified copy of the base weights: the Ocsai 2 LoRA adapter was merged in and the result was quantized to 8-bit (FP8, dynamic)")
    return f"""{base}

This repository is {what}. It is released under the [Apache License 2.0](./LICENSE). Apache 2.0 asks anyone who passes on the base model or a modified copy to include the licence, keep its attribution notices and state what was changed; the [NOTICE](./NOTICE) file here does that. Use of the model is also subject to the licence of the base model."""

def card(name, m, kind):
    repo = name + ("-lora" if kind == "lora" else "")
    other = name if kind == "lora" else name + "-lora"
    split = ("the **training split** of the Ocsai 2 data (155,612 examples; 4,744 for validation), the split the paper reports"
             if m["split"] == "paper" else
             "**all** of the Ocsai 2 data (174,842 examples: the training, validation and test splits together)")
    site = (f" Open Creativity Scoring ([openscoring.du.edu](https://openscoring.du.edu)) serves this model as `{m['site']}`."
            if m["site"] else " Open Creativity Scoring does not serve this model; it is for people who run it themselves.")
    kind_line = ("This repository holds the **LoRA adapter** (rank 64). "
                 f"A merged 8-bit copy that a server can load directly is at [`{ORG}/{other}`](https://huggingface.co/{ORG}/{other})."
                 if kind == "lora" else
                 f"This repository holds the **merged model, quantized to 8-bit (fp8, about {m['fp8_gb']} GB)**, ready to serve with vLLM on a GPU with {m['gpu_need']}. "
                 f"The LoRA adapter alone is at [`{ORG}/{other}`](https://huggingface.co/{ORG}/{other}).")
    tags = "[creativity-scoring, originality, divergent-thinking, ocsai, lora]" if kind == "lora" else "[creativity-scoring, originality, divergent-thinking, ocsai]"
    fm = f"""---
license: apache-2.0
library_name: {'peft' if kind == 'lora' else 'transformers'}
base_model: {m['base']}
{'base_model_relation: adapter' if kind == 'lora' else 'base_model_relation: quantized'}
pipeline_tag: text-generation
tags: {tags}
language: [en, es, fr, de, it, nl, pl, ru, ar, zh, he]
---
"""
    prov_fp8 = ""
    if kind == "fp8":
        prov_fp8 = ("\n- Merge and quantization: the adapter was merged into the bf16 base with `PeftModel.merge_and_unload`, then quantized with llm-compressor (FP8_DYNAMIC, no calibration data). "
                    "Not quantized: the output head and the vision and audio parts. `serving_info.json` and `recipe.yaml` record this."
                    "\n- Row-level scores differ a little between the adapter in transformers and this copy on vLLM (a near-tie can move a candidate in or out of the top five). "
                    "Agreement with human ratings was unchanged where it was checked; the self-host guide links the reports.")
    return fm + f"""
# {m['title']}{': LoRA adapter' if kind == 'lora' else ''}

An open-weight model that scores the **originality** of responses to creativity tests (Alternate Uses and similar tasks) on a 1 to 5 scale, in eleven languages. "Ocsai 2" is the training method; each model in the family is named for its base model. This one is [{m['base_name']}](https://huggingface.co/{m['base']}) fine-tuned with LoRA on {split}.{site}

{kind_line}

## Training data

{DATA}

## Prompt format and score readout

{PROMPT}

{code_lora(name, m) if kind == 'lora' else code_fp8(name, m)}

## Results

{results(m, kind)}

## Known weak spots

{weak(m)}

## Serving it

The [self-hosting guide]({GUIDE}) covers running the model on your own NVIDIA GPU or on a pay-per-second cloud GPU, what it costs, and how to keep it warm for real-time scoring. {'To serve the adapter, use the merged copy linked above; a server cannot load the adapter alone.' if kind == 'lora' else f'Needs a GPU with {m["gpu_need"]}.'}

The GPT-4.1 fine-tunes of Ocsai 2 that Open Creativity Scoring has served stop serving on 2027-01-14; the open models replace them there.

## Provenance

- Base model: [`{m['base']}`](https://huggingface.co/{m['base']}) at revision `{m['base_rev']}`.
- Training: LoRA rank 64, alpha 128, learning rate {m['lr']}, batch 16, up to 2 epochs, maximum length 384 tokens, cross-entropy on the score tokens only, seed 42, on one {m['gpu']} GPU (run `{m['run']}`). Checkpoint: {m['ckpt']}.
- Adapter weights (`adapter_model.safetensors`{' in the adapter repository' if kind == 'fp8' else ''}): SHA-256 `{m['adapter_sha']}`.{prov_fp8}

## Citation

Paper in preparation. Until it is out, cite this repository and the Open Creativity Scoring project (openscoring.du.edu).

## License

{licence(m, kind)}
"""

def notice(name, m, kind):
    ch = ("This repository contains a LoRA adapter trained on the base model. It contains no base model weights."
          if kind == "lora" else
          "This repository contains a modified copy of the base model's weights. Changes made: (1) the Ocsai 2 LoRA adapter "
          f"(run {m['run']}) was merged into the weights; (2) the merged weights were quantized to 8-bit (FP8_DYNAMIC) with llm-compressor, "
          "leaving the output head and the vision and audio components unquantized. The tokenizer and chat template are the base model's.")
    cp = "Copyright 2026 Alibaba Cloud" if m["owner"] == "Alibaba Cloud" else "Released by Google DeepMind"
    return f"""{m['title']}
An Ocsai 2 fine-tune from the Open Creativity Scoring project (https://openscoring.du.edu).

Licensed under the Apache License, Version 2.0 (see LICENSE).

Base model: {m['base']} (https://huggingface.co/{m['base']}), revision {m['base_rev']}.
{cp}. Licensed under the Apache License, Version 2.0.

{ch}
"""

for name, m in M.items():
    for kind in ("lora", "fp8"):
        d = OUT / (name + ("-lora" if kind == "lora" else ""))
        d.mkdir(parents=True, exist_ok=True)
        (d / "README.md").write_text(card(name, m, kind))
        (d / "NOTICE").write_text(notice(name, m, kind))
print("ok")
