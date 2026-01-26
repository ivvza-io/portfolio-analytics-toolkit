# portfolio-analytics-toolkit

> **Part of:** [Analytics Engineering Portfolio](https://github.com/ivvza-io/analytics-engineering-portfolio)

A lightweight, notebook-first Python toolkit used across portfolio study cases to keep notebooks focused on analysis and decisions, not repeated boilerplate.

**Why this exists:** Portfolio notebooks should emphasize analysis, interpretation, and decisions—not cross-validation wrappers, metric calculations, and plotting boilerplate. This toolkit encapsulates those reusable patterns while enforcing consistent validation and evaluation discipline.

**Not a general-purpose library:** This toolkit is scoped strictly to support portfolio study cases. It prioritizes methodological consistency and clarity over feature completeness or production readiness.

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

**Not:**
- Repeated cross-validation boilerplate
- Manual OOF record construction
- Copy-pasted metric calculations
- Redundant plotting code

This toolkit encapsulates those reusable patterns while enforcing **consistent validation discipline** across study cases:
- Group-aware CV to prevent leakage
- OOF-first evaluation (no in-sample metrics)
- Risk-aware reporting (MAE + P95 absolute error)
- Standardized uncertainty margins

**Result:** Notebooks become auditable narratives, not code dumps.

---

## Usage

This toolkit is not meant to be used standalone.
It is consumed from individual study-case repositories via their `requirements.txt` file:
```bash
# In study case requirements.txt:
portfolio-analytics-toolkit @ git+https://github.com/ivvza-io/portfolio-analytics-toolkit.git@v1.0.0
```

**Versioning:**
- Each study case pins a specific toolkit version (e.g., `@v1.0.0`)
- This ensures notebooks remain reproducible even as the toolkit evolves
- Current release: `v1.0.0` (supports SC01-SC05 baseline)

Each study case defines its own execution environment, while this toolkit provides shared analytical utilities.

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

**Design philosophy:**
- APIs are intentionally small and focused—complexity must earn its place
- Methodological consistency is prioritized over feature richness
- Functions return simple, composable outputs (DataFrames, tuples of fig/ax)
- No magic: every function does one thing and does it explicitly

**Development:**
- Editable installation is supported for toolkit development
- But study cases should always pin specific versions via `requirements.txt`
- See [VERSIONING.md](VERSIONING.md) for release strategy

> This toolkit exists to support the portfolio narrative, not to showcase software engineering complexity.

**Aligned with portfolio principles:**
- **Reproducibility before modeling** → versioned dependencies, deterministic outputs
- **Signal before sophistication** → minimal API surface, no over-engineering
- **Engineering value over metric optimization** → utilities focused on decisions, not leaderboards

---

## Relationship to Portfolio Study Cases

This toolkit is consumed by:
- [SC02 — Chemistry-Only Modeling](https://github.com/ivvza-io/sc02-chemistry-only-mechanical-properties)
- [SC03 — Generalization Across Systems](https://github.com/ivvza-io/sc03-chemistry-generalization-across-systems)
- [SC04 — Variable Influence Screening](https://github.com/ivvza-io/sc04-variable-influence-screening)
- [SC05 — Uncertainty-Aware Design Maps](https://github.com/ivvza-io/sc05-uncertainty-aware-design-maps)

Each study case pins a specific toolkit version in its `requirements.txt` to ensure reproducibility.

**For methodology and analytical conventions, see:**
→ [Portfolio Design Documentation](https://github.com/ivvza-io/analytics-engineering-portfolio/blob/main/docs/README_EXTENDED.md)

---