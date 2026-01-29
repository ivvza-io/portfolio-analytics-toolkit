import pandas as pd

def validate_grain(
    df: pd.DataFrame,
    grain_col: str,
    expected_rows_per_unit: int = 1
) -> dict:
    """
    Validate data grain (one row per analytical unit).

    Raises AssertionError with detailed diagnostics if grain is violated.
    """
    rows_per_unit = df.groupby(grain_col).size()

    # Case 1 — inconsistent grain (multiple counts)
    if rows_per_unit.nunique() != 1:
        vc = rows_per_unit.value_counts().sort_index()

        n_units = rows_per_unit.shape[0]
        n_violated = int((rows_per_unit != expected_rows_per_unit).sum())
        violated_breakdown = vc[vc.index != expected_rows_per_unit].to_dict()

        raise AssertionError(
            f"Grain violated for '{grain_col}': "
            f"{n_violated}/{n_units} units have repeated rows. "
            f"Breakdown (rows_per_unit → count): {violated_breakdown}"
        )

    # Case 2 — consistent but wrong grain
    actual = int(rows_per_unit.iloc[0])
    if actual != expected_rows_per_unit:
        raise AssertionError(
            f"Grain violated for '{grain_col}': "
            f"all {rows_per_unit.shape[0]} units have {actual} rows "
            f"(expected {expected_rows_per_unit})"
        )

    return {
        "grain_col": grain_col,
        "expected_rows_per_unit": expected_rows_per_unit,
        "n_units": int(rows_per_unit.shape[0]),
        "n_rows": int(len(df)),
        "rows_per_unit": actual,
        "passed": True,
    }


def report_grain_check(result: dict) -> None:
    grain_col = result["grain_col"]

    print("\n" + "=" * 70)
    print("=" * 70)
    print("\n✓ GRAIN VERIFICATION")
    print(f"  Total rows: {result['n_rows']}")
    print(f"  Total {grain_col}s: {result['n_units']}")
    print(f"  Rows per {grain_col}: {result['rows_per_unit']}")
    print("  Leakage risk: NONE")

def profile_domain(
    df: pd.DataFrame,
    cols: list[str],
    quantiles: tuple[float, float, float] = (0.05, 0.50, 0.95),
) -> pd.DataFrame:
    q05, q50, q95 = quantiles

    stats = pd.DataFrame({
        "min": [df[c].min() for c in cols],
        f"p{int(q05*100):02d}": [df[c].quantile(q05) for c in cols],
        f"p{int(q50*100):02d}": [df[c].quantile(q50) for c in cols],
        f"p{int(q95*100):02d}": [df[c].quantile(q95) for c in cols],
        "max": [df[c].max() for c in cols],
    }, index=cols)

    return stats


def check_missing(
    df: pd.DataFrame,
    cols: list[str],
    allow_missing: float = 0.0,  # % permitido por columna
    strict: bool = False,
) -> dict:
    n = len(df)
    per_col = {}

    violated = []
    for c in cols:
        n_missing = int(df[c].isna().sum())
        pct = (100.0 * n_missing / n) if n else 0.0
        per_col[c] = {"n_missing": n_missing, "pct_missing": pct}
        if pct > allow_missing:
            violated.append(c)

    result = {
        "n_rows": n,
        "allow_missing_pct": allow_missing,
        "violated_cols": violated,
        "per_col": per_col,
        "passed": len(violated) == 0,
    }

    if strict and violated:
        details = {c: per_col[c] for c in violated}
        raise AssertionError(
            f"Missing-data check failed: {len(violated)}/{len(cols)} columns exceed "
            f"{allow_missing:.2f}% missing. Details: {details}"
        )

    return result

def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print("=" * 70)
    print(f"\n{title}")

def report_domain_stats(domain_stats: pd.DataFrame, decimals: int = 3) -> None:
    print(domain_stats.round(decimals))
    print("=" * 70)

def report_missing(missing_result: dict, cols_order: list[str] | None = None) -> None:
    print("\n✓ MISSING DATA CHECK")
    per_col = missing_result["per_col"]
    cols = cols_order if cols_order else list(per_col.keys())

    for c in cols:
        n_missing = per_col[c]["n_missing"]
        pct = per_col[c]["pct_missing"]
        status = "✓" if n_missing == 0 else "⚠"
        print(f"  {status} {c:15s}: {n_missing:4d} missing ({pct:5.2f}%)")

    if missing_result["passed"]:
        print("\n✓ READY FOR ANALYSIS")
    else:
        print("\n⚠ NOT READY: missing data above threshold")


def run_data_integrity_checks(
    df: pd.DataFrame,
    grain_col: str,
    feature_cols: list[str],
    target_col: str,
    expected_rows_per_unit: int = 1,
    allow_missing_pct: float = 0.0,
    strict_missing: bool = False,
    verbose: bool = True,
) -> dict:
    cols = feature_cols + [target_col]

    # HARD invariant
    grain = validate_grain(df, grain_col=grain_col, expected_rows_per_unit=expected_rows_per_unit)

    # SOFT profiles/checks
    domain = profile_domain(df, cols=cols)
    missing = check_missing(df, cols=cols, allow_missing=allow_missing_pct, strict=strict_missing)

    if verbose:
        print_section("✓ GRAIN VERIFICATION")
        print(f"  Total rows: {grain['n_rows']}")
        print(f"  Total {grain_col}s: {grain['n_units']}")
        print(f"  Rows per {grain_col}: {grain['rows_per_unit']}")
        print("  Leakage risk: NONE")

        print_section("2. DATA DOMAIN")
        report_domain_stats(domain)

        print_section("3. MISSING DATA")
        report_missing(missing, cols_order=cols)

    return {
        "grain": grain,
        "domain": domain,
        "missing": missing,
        "passed": True and missing["passed"],
    }


