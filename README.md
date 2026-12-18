# Ocsai-Py

> **Self-host the open Ocsai 2 model:** see [docs/self-hosting-ocsai2.md](docs/self-hosting-ocsai2.md).
> Using a coding agent? Give it [SELF_HOST_AGENT.md](SELF_HOST_AGENT.md) and it will talk you through setup.

These are the materials for training and analyzing Ocsai - a model for evaluating various Originality Scoring tasks with Large Language models.

This includes:
- resources pertaining to the training of Ocsai 2
- tools for training automated scoring models
- [materials related to confidence measures and weighted probabilistic scoring](notebooks/confidence/LogProbsOcsai1.ipynb).


## Further Information
### Citations 

Forthcoming

### Data

Ocsai is trained on a great deal of data, from a number of past studies. The training data for the paper [Beyond semantic distance: Automated scoring of divergent thinking greatly improves with large language models](https://github.com/massivetexts/ocsai/tree/main/data/ocsai1) is in the data folder, but please see the Dataset preparation notebook at [cleanDatasets.ipynb](./notebooks/ocsai2-dataprep/cleanDatasets.ipynb) to see all include datasets in Ocsai2 and citations.

### Other links

- Associated research: [DOI: 10.13140/RG.2.2.32393.31840](https://doi.org/10.13140/RG.2.2.32393.31840)
- Drawing Originality Image Processing Models: [ocsai-d](https://huggingface.co/collections/massivetexts/ocsai-d)


## Usage
### Live Version

The live website is accessible through [openscoring.du.edu](https://openscoring.du.edu/) with online access to test the Ocsai.

### Installing the Library

The code used in preparation is bundled in a library. It can be installed as follows: 

```
pip install git+https://www.github.com/massivetexts/ocsai.git
```

If you want a sandboxed virtual environment to try the code in this repository's notebooks:

```bash
git clone https://www.github.com/massivetexts/ocsai && cd ocsai
uv sync
```

This will make a virtual environment available in `./.venv`

### Training open-weight models

`ocsai.train.open_sft` fine-tunes open-weight models (Gemma, Qwen and others) on Ocsai 2's data,
with restart-safe checkpoints and the 41-candidate x.y readout. Install it with the `train` extra
(`pip install "ocsai[train] @ git+https://www.github.com/massivetexts/ocsai.git"`, or
`uv sync --extra train`). See [docs/open-weight-training.md](docs/open-weight-training.md).
