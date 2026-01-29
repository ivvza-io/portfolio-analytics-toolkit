# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-01-29

### Added

**Core Modules**
- `cv/` — Group-aware cross-validation and OOF prediction generation
  - `build_oof_predictions()` — GroupKFold with OOF records
  - `summarize_folds()` — Fold-level summary statistics
  - `metrics_by_fold()` — Per-fold metric calculation

- `metrics/` — OOF-first evaluation metrics
  - `mae()` — Mean absolute error
  - `p95_abs_error()` — 95th percentile absolute error (tail risk)
  - `metrics_from_oof()` — Comprehensive aggregation (MAE, RMSE, R², P95)
  - `q_summary()` — Quantile-based summaries
  - `iqr()` — Interquartile range

- `importance/` — Permutation importance utilities
  - `compute_permutation_importance()` — Model-agnostic importance
  - `importance_by_fold()` — Fold-level aggregation

- `grids/` — 2D grid generation for design maps
  - `build_2d_prediction_grid()` — Regular feature space grid

- `uncertainty/` — Conformal-style uncertainty quantification
  - `calculate_uncertainty_margin()` — Global margin from OOF residuals
  - `build_robust_region_mask()` — Binary decision regions

- `plots/` — Reusable visualization suite (17 functions)
  - Core: actual vs predicted, residual histograms, P95 bars, importance, domain distributions, CV stability, model comparisons
  - Surfaces: mean surface, lower bound, risk zones, robust region maps
  - Bands: uncertainty bands on scatter plots

- `validation/` — Data integrity and grain checks
  - `validate_grain()` — One-row-per-unit verification
  - `report_grain_check()` — Formatted grain report
  - `profile_domain()` — Domain statistics (min, P01, P50, P99, max)
  - `check_missing()` — Missing value detection
  - `report_domain_stats()` — Domain summary table
  - `report_missing()` — Missing value table
  - `run_data_integrity_checks()` — Complete validation suite

- `io/` — Input/output and path resolution
  - `resolve_project_root()` — Project root detection
  - `resolve_dataset_path()` — Dataset ID to file path resolution
  - `load_public_dataset()` — Load with column validation

- `style/` — Consistent matplotlib styling
  - `set_matplotlib_style()` — Configure matplotlib RC params
  - `apply_axes_format()` — Format individual axes
  - `DEFAULT_PALETTE` — Named color dictionary
  - `MODEL_COLORS` — Model-specific color mapping
  - `SEQUENTIAL`, `DIVERGING` — Colormaps

### Documentation
- README.md with motivation, scope, and usage examples
- VERSIONING.md with semantic versioning policy
- CHANGELOG.md (this file)
- Module-level docstrings and function documentation

### Study Cases
- Supports SC02-SC05 baseline portfolio release
  - SC02: Chemistry-only modeling 
  - SC03: Generalization across systems
  - SC04: Variable influence screening 
  - SC05: Uncertainty-aware design maps 

### Design Principles
- OOF-first discipline (no in-sample metrics)
- Risk-aware reporting (P95 + MAE)
- Group-aware validation (prevent leakage)
- Notebook-first API (composable fig/ax, simple DataFrames)
- Lightweight scope (no over-engineering)
- Reproducibility first (deterministic seeds, consistent paths)

---

[1.0.0]: https://github.com/ivvza-io/portfolio-analytics-toolkit/releases/tag/v1.0.0