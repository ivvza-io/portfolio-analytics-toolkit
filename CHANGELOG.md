# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.0.0] - 2026-01-26

### Added
- Initial release of portfolio analytics toolkit
- `cv/` module: Group-aware cross-validation and OOF generation
- `metrics/` module: MAE, RMSE, R², P95 absolute error, fold summaries
- `importance/` module: Permutation importance wrappers
- `grids/` module: 2D design grid generation
- `uncertainty/` module: Conformal-style uncertainty margins
- `plots/` module: Reusable plotting utilities
- `io/` module: Project-root-aware dataset loading
- `style/` module: Consistent matplotlib styling

### Documentation
- README.md with usage examples
- VERSIONING.md with release strategy
- CHANGELOG.md (this file)

### Study Cases
- Supports SC01-SC05 baseline portfolio release

---

[1.0.0]: https://github.com/ivvza-io/portfolio-analytics-toolkit/releases/tag/v1.0.0