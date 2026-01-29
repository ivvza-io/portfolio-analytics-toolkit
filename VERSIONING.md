# Versioning Strategy

This toolkit uses **semantic versioning** aligned with portfolio study case releases.

---

## Version Format

`MAJOR.MINOR.PATCH`

- **MAJOR:** Breaking API changes (rare for this portfolio-scoped toolkit)
- **MINOR:** New features, new study cases, or non-breaking enhancements
- **PATCH:** Bug fixes, documentation updates, performance improvements

---

## Current Releases

| Version | Study Cases Supported | Release Date | Status |
|---------|----------------------|--------------|--------|
| v1.0.0  | SC02-SC05 baseline   | 2026-01-26   | ✅ Stable |

---

## Pinning Strategy

Each study case pins its toolkit version in `requirements.txt`:

```txt
portfolio-analytics-toolkit @ git+https://github.com/ivvza-io/portfolio-analytics-toolkit.git@v1.0.0
```

**Why pinning matters:**
- **Reproducibility:** Running SC02 notebooks today uses the same toolkit as when published
- **Independence:** Toolkit updates don't break previously published study cases  
- **Traceability:** Clear mapping between study cases and toolkit versions

---

## Development Workflow

**Stable releases:**
- `main` branch contains the latest stable release
- Tagged with `vX.Y.Z`
- Study cases always reference tagged versions

**Development:**
- `dev` branch for work in progress (if applicable)
- Not consumed by published study cases
- Merged to `main` when stable

---

## Backward Compatibility

Within `v1.x.x` releases:
- **MINOR** updates are backward compatible
- Existing study cases continue to work without modification
- New features are additive, not breaking

**MAJOR** version bumps (e.g., `v2.0.0`) may introduce breaking changes:
- Study cases will explicitly document if they require toolkit upgrade
- Old study cases continue to work with their pinned v1.x.x versions

---

## Release Process

When releasing a new version:

1. **Update CHANGELOG.md** with changes
2. **Bump version** in `pyproject.toml`
3. **Bump version** in `portfolio_analytics_toolkit/__init__.py`
4. **Tag the commit:**
   ```bash
   git tag -a vX.Y.Z -m "Release vX.Y.Z: description"
   ```
5. **Push the tag:**
   ```bash
   git push origin vX.Y.Z
   ```
6. **Update this file** (VERSIONING.md) with release notes
7. **Document in study cases** if they require updates

---

## Version History

### v1.0.0 (2026-01-26)

**Initial stable release supporting SC02-SC05 baseline**

**Features:**
- `cv/` — Group-aware cross-validation and OOF record generation
- `metrics/` — MAE, RMSE, R², P95 absolute error, fold-level summaries
- `importance/` — Permutation importance wrappers
- `grids/` — 2D design grid generation for contour plots
- `uncertainty/` — Empirical conformal-style margins from residuals
- `plots/` — Reusable plotting helpers (17 functions across 3 submodules)
- `io/` — Project-root-aware dataset loading
- `style/` — Consistent matplotlib styling (colors, RC params, axis formatting)
- `validation/` — Data integrity checks (grain, domain, missing values)

**Supported study cases:**
- SC02 — Chemistry-Only Modeling 
- SC03 — Generalization Across Systems 
- SC04 — Variable Influence Screening 
- SC05 — Uncertainty-Aware Design Maps 

**Design principles:**
- OOF-first discipline (no in-sample metrics)
- Risk-aware reporting (P95 + MAE)
- Group-aware validation (prevent leakage)
- Lightweight, notebook-first scope
- Full reproducibility

---