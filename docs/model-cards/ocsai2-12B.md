---
license: apache-2.0
library_name: transformers
base_model: google/gemma-4-12B-it
base_model_relation: quantized
pipeline_tag: text-generation
tags: [creativity-scoring, originality, divergent-thinking, ocsai]
language: [en, es, fr, de, it, nl, pl, ru, ar, zh, he]
---

# Ocsai 2 (Gemma 4 12B)

An open-weight model that scores the **originality** of responses to creativity tests (Alternate Uses and similar tasks) on a 1 to 5 scale, in eleven languages. "Ocsai 2" is the training method; each model in the family is named for its base model. This one is [Gemma 4 12B](https://huggingface.co/google/gemma-4-12B-it) fine-tuned with LoRA on **all** of the Ocsai 2 data (174,842 examples: the training, validation and test splits together). Open Creativity Scoring ([openscoring.du.edu](https://openscoring.du.edu)) serves this model as `ocsai2-12B`.

This repository holds the **merged model, quantized to 8-bit (fp8, about 15 GB)**, ready to serve with vLLM on a GPU with 24 GB or more (L4, A10, RTX 3090/4090). The LoRA adapter alone is at [`massivetexts/ocsai2-12B-lora`](https://huggingface.co/massivetexts/ocsai2-12B-lora).

## Training data

The training data are human originality ratings from earlier divergent-thinking studies (Acar et al., 2024; Beaty et al., 2018; Beaty & Silvia, 2012; DiStefano et al., 2024; Dumas et al., 2020; Hass, 2017; Hass et al., 2018; Hofelich Mohr et al., 2016; Patterson et al., 2023; Silvia et al., 2008, 2009, 2017; Yang et al., 2023): 101,063 unique responses in eleven languages (English, Spanish, French, German, Italian, Dutch, Polish, Russian, Arabic, Chinese and Hebrew), each source rescaled to 1 to 5. Only the Alternate Uses Task is multilingual; the other four task types are English only. Ocsai 2 is cross-lingual: responses are machine-translated, responses that express the same idea are clustered across languages, and each cluster gets one score, so the same idea scores the same in any language. Each cluster contributes original-language and translated rows.

## Prompt format and score readout

Two chat messages, rendered with the tokenizer's chat template with `enable_thinking=False`:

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

Because the score is three tokens, the five most likely next tokens are not the five most likely scores. The code below does this exactly as the evaluation did.

```bash
git clone https://github.com/massivetexts/ocsai && cd ocsai
pip install -e ".[serve]" "vllm>=0.35" redis
export OCSAI2_SERVER_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
python scripts/serving/ocsai2_vllm_server.py --model massivetexts/ocsai2-12B --variant ocsai2-12B --port 8000
```

```python
import os, pandas as pd
from ocsai.inference import Open_Ocsai2_Scorer

os.environ.update(OCSAI2_OPEN_URL="http://127.0.0.1:8000", OCSAI2_OPEN_VARIANT="ocsai2-12B",
                  OCSAI2_OPEN_TOKEN=os.environ["OCSAI2_SERVER_TOKEN"])
df = pd.DataFrame({"type": ["uses"], "prompt": ["brick"], "response": ["a doorstop"]})
out = Open_Ocsai2_Scorer().originality_df(df, model="ocsai2-open", top_probs=5, score_name="originality")
print(out[["response", "originality", "confidence"]])   # weighted@5 and its confidence
```

The server reads `serving_info.json` in this repository for the chat template setting. Over plain HTTP, `POST /score` with `{"rows": [{"system": ..., "user": ...}]}` returns `score_5`, `confidence_5`, `top` and the five candidates behind them.

**Tested versions.** The reference scores for this repository were made with vLLM 0.35.0. On 2026-12-25 the code above was run as written from this repository with vLLM 0.36.0 (torch 2.14.0, transformers 5.27.1) on one L4 (24 GB): over 500 test rows its weighted@5 scores matched the saved vLLM 0.35.0 scores at r = .999999, RMSE = 0.001.

## Results

This model was trained on all of the data, including the test set, so it has **no held-out result of its own**. The numbers below are from its paper-split twin, [`massivetexts/ocsai2-12B-paper`](https://huggingface.co/massivetexts/ocsai2-12B-paper): the same base model and method, trained on the training split only (at learning rate 5e-5, where this model used 3e-5). Read them as an estimate for this model, not a measurement of it.

Pearson *r* with human ratings and RMSE on the 1 to 5 scale, on the 14,486-response test set. **One training run, one seed.**

| Paper-split twin, 14,486 test responses | *r* | RMSE |
|---|---:|---:|
| weighted@5 (the reported score) | .815 | 0.474 |
| top-1 (most likely score) | .787 | 0.521 |

For reference, the GPT-4.1-mini Ocsai 2 fine-tune scored *r* = .824, RMSE 0.461 (weighted@5) on the same responses. These numbers were measured with the LoRA adapter on the bf16 base model in transformers. The merged fp8 copy in this repository scores the same responses slightly differently row by row (see Provenance) with no measured loss of agreement with human ratings.

## Known weak spots

- **Languages with little original-language training data.** Agreement is lower where few responses were collected in the language itself (figures from the paper-split twin): Arabic (*r* = .44, RMSE 0.93, *n* = 113), Spanish (.59, 0.50, *n* = 91), Hebrew (.65, 0.76, *n* = 123) and Italian (.68, 0.55, *n* = 1,229). English: *r* = .849, RMSE 0.458 (*n* = 5,701). The small test sets make these estimates wide.
- **Unseen tasks.** On task types that were not in training, agreement is lower than on the trained tasks. There Ocsai 2 (Gemma 4 31B) was roughly level with the GPT-4.1-mini version of Ocsai 2; this model has no separate result reported on those tasks. Check agreement with human ratings on your own task before relying on the scores.
- **One run.** Each model was trained once; no seed-to-seed spread has been measured.
- Scores estimate human originality judgments. They are not a measure of a person.

## Serving it

The [self-hosting guide](https://github.com/massivetexts/ocsai/blob/main/docs/self-hosting-ocsai2.md) covers running the model on your own NVIDIA GPU or on a pay-per-second cloud GPU, what it costs, and how to keep it warm for real-time scoring. Needs a GPU with 24 GB or more (L4, A10, RTX 3090/4090).

The GPT-4.1 fine-tunes of Ocsai 2 that Open Creativity Scoring has served stop serving on 2027-01-14; the open models replace them there.

## Provenance

- Base model: [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it) at revision `43c9d014b231474fa7212dbb48a762566c2b255d`.
- Training: LoRA rank 64, alpha 128, learning rate 3e-5, batch 16, up to 2 epochs, maximum length 384 tokens, cross-entropy on the score tokens only, seed 42, on one H100 GPU (run `all-g12b-lr3e5-20261218/gemma4_12b_lora64_all`). Checkpoint: final weights, step 10,674 (the run was set to stop there).
- Adapter weights (`adapter_model.safetensors` in the adapter repository): SHA-256 `52b0ec270026c35de6faa7ff527c6e8595e26f5ffc7607f9d8ac866fc009ad09`.
- Merge and quantization: the adapter was merged into the bf16 base with `PeftModel.merge_and_unload`, then quantized with llm-compressor (FP8_DYNAMIC, no calibration data). Not quantized: the output head and the vision and audio parts. `serving_info.json` and `recipe.yaml` record this.
- Row-level scores differ a little between the adapter in transformers and this copy on vLLM (a near-tie can move a candidate in or out of the top five). Agreement with human ratings was unchanged where it was checked; the self-host guide links the reports.

## Citation

Paper in preparation. Until it is out, cite this repository and the Open Creativity Scoring project (openscoring.du.edu).

## License

The base model, [`google/gemma-4-12B-it`](https://huggingface.co/google/gemma-4-12B-it), is released by Google DeepMind under the Apache License 2.0. Its model card gives the licence as Apache 2.0 and links to the [Gemma 4 license](https://ai.google.dev/gemma/docs/gemma_4_license), which is the Apache 2.0 text (the link now redirects to gemma.ai). The older Gemma Terms of Use say they cover earlier Gemma models and point to that page for Gemma 4. The base repository has no NOTICE file. (Read 2026-12-24.)

This repository is a modified copy of the base weights: the Ocsai 2 LoRA adapter was merged in and the result was quantized to 8-bit (FP8, dynamic). It is released under the [Apache License 2.0](./LICENSE). Apache 2.0 asks anyone who passes on the base model or a modified copy to include the licence, keep its attribution notices and state what was changed; the [NOTICE](./NOTICE) file here does that. Use of the model is also subject to the licence of the base model.
