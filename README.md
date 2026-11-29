# PhenoBridge

[中文](README.cn.md) · [Methods](docs/METHODS.md) · [Data formats](docs/DATA.md) · [Workflow](docs/REPRODUCIBILITY.md)

PhenoBridge ranks candidate disease genes from patient HPO terms by combining biomedical graph embeddings with phenotype-specific path evidence.

Training and scoring settings are configured in `configs/default.json`.

## Features

- GAT encoding, bilinear relation prediction and typed negative sampling.
- Information-content weighting, bounded simple-path evidence and similarity fusion.
- GraphML, PrimeKG CSV and canonical TSV interfaces.
- Validation-based alpha selection, Top-k/MRR evaluation and ablations.
- Cohort QC, reproducible validation splits, shared label masking and resumable experiments.

## Installation and data

Python 3.10+, inside a virtual environment:

```bash
python -m pip install -e ".[train]"
```

Place one GraphML file and the `DDD.dataset.tsv` / `MCRD.dataset.tsv` tables in `data/source/`. Then run:

```bash
phenobridge prepare --source data/source --output data/prepared
phenobridge experiment --prepared data/prepared --config configs/default.json --output runs/experiment
```

Preparation validates the supplied HPO resources, applies cohort QC, reserves 20% of DDD for validation, and removes the union of direct cohort phenotype–causal-gene edges before training. Identical phenotype/label profiles stay together. The remaining DDD cases and all eligible MCRD cases form the held-out tests. Use `prepare --validation PATH` to supply an independent validation cohort instead. See [data formats](docs/DATA.md) and the [workflow](docs/REPRODUCIBILITY.md).

Running an experiment writes `runs/experiment/summary.tsv`, per-cohort case ranks, all three ablations, and the validation-selected alpha. Resume an interrupted experiment with the same command plus `--resume`.

Rank with an existing model:

```bash
phenobridge rank --graph data/prepared/graph --model runs/experiment/model --selection runs/experiment/alpha.json --hpo HP:0001250 HP:0001263 --top-k 30 --output outputs/ranking.tsv
```

Rankings include each score component; evaluation supports the full model, similarity-only and no-IC variants.

## Development

```bash
python -m pip install -e ".[train,dev]"
pytest -q
ruff check .
ruff format --check .
python -m build
```

[Apache-2.0 licensed](LICENSE), with GitHub Actions and [software citation metadata](CITATION.cff). Data, weights and generated outputs are excluded from Git. Repository: [cskyan/PhenoBridge](https://github.com/cskyan/PhenoBridge).
