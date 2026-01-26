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

| Version | Study Cases Supported | Release Date | Notes |
|---------|----------------------|--------------|-------|
| v1.0.0  | SC01-SC05 baseline   | 2026-01-26   | Initial release |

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
- `dev` branch for work in progress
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

## Release Checklist

When releasing a new version:

1. **Update CHANGELOG.md** with changes
2. **Tag the commit:**
```bash
   git tag v1.x.x
```
3. **Push the tag:**
```bash
   git push origin v1.x.x
```
4. **Update VERSIONING.md** with release notes
5. **Document in study cases** if they require updates

---

## Version History

### v1.0.0 (2026-01-26)

**Initial release supporting SC01-SC05 baseline**

Features:
- `cv/` — Group-aware cross-validation and OOF record generation
- `metrics/` — MAE, RMSE, R², P95 absolute error, fold-level summaries
- `importance/` — Permutation importance wrappers
- `grids/` — 2D design grid generation for contour plots
- `uncertainty/` — Empirical conformal-style margins from residuals
- `plots/` — Reusable plotting helpers (actual vs predicted, P95 bars, etc.)
- `io/` — Project-root-aware dataset loading
- `style/` — Consistent matplotlib styling

Supported study cases:
- SC01 — Reproducible Data Foundation
- SC02 — Chemistry-Only Modeling
- SC03 — Generalization Across Systems
- SC04 — Variable Influence Screening
- SC05 — Uncertainty-Aware Design Maps

---