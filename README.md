# Information Consistency — Entity Consistency Score (ECS)

Research pipeline for evaluating information consistency in multilingual economic news summaries through domain-significant entity preservation.

## Setup

```bash
pip install -r requirements.txt
```

The dataset is ~166 MB. For GitHub you need **Git LFS** before cloning/pushing:

```bash
brew install git-lfs   # macOS
git lfs install
git lfs pull           # after clone
```

## Data

| Path | Description |
|------|-------------|
| `data/raw/dataset.xlsx` | Source corpus: texts, summaries (ru/en), metadata |
| `data/gazetteer.json` | Built gazetteer (geography, products, ITC) |

## Usage

```bash
# 1. Dataset EDA
python scripts/eda_dataset.py
# or: jupyter notebook notebooks/01_dataset_eda.ipynb

# 2. Build / refresh gazetteer
python scripts/build_gazetteer.py

# 3. Run ECS pipeline
python scripts/run_pipeline.py --limit 1000   # test
python scripts/run_pipeline.py              # full corpus

# 4. Visualize results
jupyter notebook notebooks/02_ecs_results.ipynb
jupyter notebook notebooks/03_error_analysis.ipynb
```

## Project structure

```
configs/          entity weights, measure patterns, comparison pairs
data/raw/         dataset
data/             gazetteer.json
src/              extraction, scoring, analysis
scripts/          CLI entry points
notebooks/        EDA and results visualization
results/          pipeline outputs (CSV, JSON, figures)
```

## Comparison pairs

| pair_id | Source | Target |
|---------|--------|--------|
| text_ru | text | summary_ru |
| text_en | text | summary_en |
| ru_en | summary_ru | summary_en |

## Outputs

- `results/article_scores.csv` — per-article ECS/CES by pair
- `results/ecs_by_language.csv` — aggregated by `orig_lang`
- `results/error_breakdown.json` — error analysis by entity type
