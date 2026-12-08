# Deduplication-experiments

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

A benchmark of deduplication and entity-resolution methods on Kaggle and academic datasets.

## Setup

Requires Python 3.12.

```bash
make create_environment   # python -m venv .venv
make requirements         # pip install -e ".[dev,embeddings]"
make test
make data                 # download and prepare the datasets (see below)
make smoke                # run every method once on Febrl 3 and the restaurants
make candidates           # split every dataset and build its frozen candidate pairs
make experiment DATASET=cora METHOD=graph_clustering.connected_components
                          # tune on validation, test once, save to reports/results/
make experiments          # every method on every dataset (about 6.5 h), resuming
make report               # results tables in reports/tables/
make plots                # results charts in reports/figures/
```

`make experiments` skips every run that already has a `result.json`, whatever code or settings
it used. After changing a method or its settings, move or delete its folders in
`reports/results/` first. `reports/tables/health.md` shows how many commits a result spans.

Skroutz is not part of `make experiments`. Run it on its own (about 6-8 h after its candidate
sets, which take about 1.5-2 h):

```bash
python -m dedup_bench.blocking.candidates skroutz
python -m dedup_bench.experiment run-all --dataset skroutz
```

## Limitations

- **Methods not run on Skroutz (out of memory).** The supervised random forest (unlimited
  depth, 500 trees: 2 GB on PriceRunner, about 14 GB on Skroutz), hierarchical clustering and
  embedding agglomerative clustering (a dense distance matrix per connected group of pairs,
  about 13 GB for a 40,000-record group) would exhaust a 16 GB machine. They are listed under
  `excluded` in `configs/experiment.json`, marked `excluded` in the results tables and
  explained in `reports/tables/health.md`.
- **Skroutz runs still missing.** Markov clustering and embedding HDBSCAN had bugs that are now
  fixed (merged unrelated records; crashed on large splits), so they have no Skroutz results. One
  gradient boosting seed was cut short and removed, so its Skroutz scores are means of 4 seeds,
  not 5. `run-all --dataset skroutz` runs only what is missing.
- **Embedding runtimes are too low.** In the recorded runs, seeds after the first reused its
  encoded texts (about 24 s for the first seed and 5 s for the last, HDBSCAN on Abt-Buy). Every
  seed now encodes its own texts, which the runtimes will show after the next full run.
- **Markov results on the other five datasets are out of date.** They were produced before the
  fix above, so the tables and charts show wrong Markov scores until those runs are repeated.
- **Memory guard, currently off.** `run-all` can stop and report any run that leaves less than
  `min_free_memory_mb` of the machine's memory free. It is set to 0 in `configs/experiment.json`,
  so nothing stops a run from using up the memory; 2048 keeps 2 GB free.

## Data

`make data` downloads six datasets into `data/raw/` (with SHA-256 checksums) and prepares
each one in `data/processed/<dataset>/`: `records.parquet` (shuffled records with neutral
IDs) and `truth.parquet` (the true entity of every record). The Kaggle downloads need a
Kaggle API token in the `KAGGLE_API_TOKEN` environment variable.

`records_normalised.parquet` holds the same records with light, shared normalisation: accents
stripped, case-folded, punctuation and spacing collapsed, and phone numbers reduced to digits.
No stemming, stopword removal or spelling correction, since names, model codes and typos are
what tells entities apart. Every method of the benchmark reads this file.

| Dataset | Domain | Source | Records | Entities | Card |
|---|---|---|---:|---:|---|
| Febrl 3 | synthetic people | `recordlinkage` package | 5,000 | 2,000 | [febrl3](references/febrl3.md) |
| Restaurants | restaurant listings | Kaggle | 864 | 752 | [restaurants](references/restaurants.md) |
| PriceRunner | product offers | Kaggle | 35,311 | 13,233 | [pricerunner](references/pricerunner.md) |
| Skroutz | product offers | Kaggle | 238,170 | 63,995 | [skroutz](references/skroutz.md) |
| Abt-Buy | product offers | Leipzig | 2,173 | 1,076 | [abt_buy](references/abt_buy.md) |
| Cora | citations | HPI | 1,879 | 182 | [cora](references/cora.md) |

## Results

`reports/tables/` has one table per metric, and `reports/figures/` the charts. Runtimes compare
methods within a dataset, not across datasets: Skroutz ran on a different computer.

![Test F1 by method](reports/figures/scores.png)

![Active learning by number of labels](reports/figures/label_curve.png)

![Score against runtime](reports/figures/cost.png)

## Project Organization

```
├── Makefile               <- Commands such as `make data`; `make help` lists them
├── configs
│   ├── models.json        <- Search space of every method
│   ├── tuning.json        <- How the search spaces are searched
│   ├── datasets.json      <- Fields each dataset is blocked and matched on
│   └── experiment.json    <- Datasets, seeds, split shares and excluded methods
├── data                   <- Not in git
│   ├── raw                <- Downloads, never changed
│   ├── processed          <- Records and truth in one common format
│   └── interim            <- Frozen candidate pairs per dataset and seed
├── references             <- One card per dataset
├── reports
│   ├── results            <- One result.json per run
│   ├── tables             <- Written by `make report`
│   └── figures            <- Written by `make plots`
├── tests                  <- Unit tests, run with `make test`
└── dedup_bench
    ├── config.py          <- Paths
    ├── dataset.py         <- Download, prepare and normalise the datasets
    ├── splits.py          <- Entity-disjoint train / validation / test splits
    ├── blocking           <- Candidate pairs from TF-IDF nearest neighbours
    ├── baselines.py       <- Exact match
    ├── clustering         <- Graph and embedding clustering
    ├── embeddings.py      <- Sentence embeddings and their pair scores
    ├── probabilistic.py   <- Splink and ECM
    ├── learned.py         <- Active learning and supervised classifiers
    ├── tuning.py          <- Grid, random and Optuna search
    ├── evaluation         <- Clustering and blocking metrics
    ├── experiment.py      <- Tune on validation, test once, save the result
    ├── report.py          <- Results tables
    ├── plots.py           <- Results charts
    └── smoke.py           <- Runs every method once
```
