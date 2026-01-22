# portfolio-analytics-toolkit

A lightweight, notebook-first Python toolkit used across my portfolio study cases to keep notebooks focused on analysis and decisions, not repeated boilerplate.

This is **not** a general-purpose library. It is a small set of reusable utilities shared across study-case repositories (CV/OOF helpers, metrics, plotting, and dataset loading).

---

## Scope

This toolkit provides small, focused utilities for:

- Group-aware cross-validation and out-of-fold (OOF) records
- Error metrics and fold-level summaries
- Permutation importance helpers
- 2D design grids for contour and design maps
- Empirical uncertainty margins from residual distributions
- Reusable plotting helpers returning `(fig, ax)`
- Public dataset loading with project-root resolution

---

## Why this exists

Notebooks in a portfolio should emphasize:
- analysis and interpretation
- decisions and takeaways
- results and visual evidence

Repeated logic (cross-validation wrappers, OOF record builders, metrics, common plots, dataset loading) lives here to keep notebooks concise.

---

## Usage

This toolkit is not meant to be used standalone.

It is consumed from individual study-case repositories via their `requirements.txt` file:

```bash
pip install git+https://github.com/ivvza-io/portfolio-analytics-toolkit.git
```
Each study case defines its own execution environment, while this toolkit provides shared analytical utilities used across those notebooks.

---

## Minimal example

The following example illustrates how the toolkit is used inside a study-case notebook.

```python
import matplotlib.pyplot as plt

from portfolio_analytics_toolkit.io import load_public_dataset
from portfolio_analytics_toolkit.cv import build_oof_predictions
from portfolio_analytics_toolkit.metrics import metrics_from_oof
from portfolio_analytics_toolkit.plots import plot_p95_abs_error_hbar

# Load a public dataset (see layout below)
df = load_public_dataset(
    dataset_id_or_path="sc02",
    required_columns=["Mn", "Mg", "uts_mpa", "heat_num"],
)

models = {
    "ridge": ridge_model,
    "poly": poly_model,
}

oof_df = build_oof_predictions(
    df=df,
    models=models,
    feature_cols=["Mn", "Mg"],
    target_col="uts_mpa",
    group_col="heat_num",
    n_splits=5,
)

metrics_df = metrics_from_oof(oof_df)

fig, ax = plot_p95_abs_error_hbar(metrics_df)
plt.show()
```
---

## Public dataset layout

Datasets are resolved relative to the detected project root using the following convention:

```text
data/public/
  <dataset_id>/
    dataset.parquet or dataset.csv
```
This convention allows notebooks to be executed from `notebooks/`
without changing the working directory.

---

## Package structure
```
portfolio_analytics_toolkit/
        ├── cv/
        ├── metrics/
        ├── importance/
        ├── grids/
        ├── uncertainty/
        ├── plots/
        ├── io/
        └── style/
```
---

## Notes

- APIs are intentionally small and may evolve as study cases are added.
- For local development of the toolkit itself, editable installation is supported, but this is not the intended usage path for study cases.
