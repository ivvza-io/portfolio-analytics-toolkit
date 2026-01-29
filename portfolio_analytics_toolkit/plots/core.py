from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import pandas as pd

from portfolio_analytics_toolkit.style import DEFAULT_PALETTE, MODEL_COLORS

def plot_actual_vs_predicted(oof_df, models_dict, palette=None):
    '''
    Actual vs predicted scatter plots (OOF), one panel per model_id.

    Expects columns in oof_df:
    - 'model_id', 'y_true', 'y_pred'
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    models = list(models_dict.keys())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df['model_id'] == model]
        color = MODEL_COLORS.get(model, palette['neutral'])

        ax.scatter(g['y_true'], g['y_pred'], alpha=0.6, color=color)
        lo, hi = g['y_true'].min(), g['y_true'].max()

        ax.plot([lo, hi], [lo, hi], color=palette['neutral'])
        ax.set_title(f'Actual vs Predicted (OOF) — {model}')
        ax.set_xlabel('Actual UTS (MPa)')
        ax.set_ylabel('Predicted UTS (MPa)')

    fig.tight_layout()
    return fig, axes


def plot_residual_hist(oof_df, models_dict, palette=None):
    '''
    Residual histograms (OOF), one panel per model_id.

    Expects columns in oof_df:
    - 'model_id', 'residual'
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    models = list(models_dict.keys())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df['model_id'] == model]
        color = MODEL_COLORS.get(model, palette['neutral'])

        ax.hist(g['residual'], bins=30, color=color, alpha=0.75)
        ax.set_title(f'Residual distribution — {model}')
        ax.set_xlabel('Residual (MPa)')
        ax.set_ylabel('Count')
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.grid(which='minor', linestyle='--')

    fig.tight_layout()
    return fig, axes


def plot_p95_abs_error(metrics_df, palette=None):
    '''
    Bar plot of p95 absolute error by model.

    Expects columns in metrics_df:
    - 'model_id', 'p95_abs_error'
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(metrics_df['model_id'], metrics_df['p95_abs_error'], color=palette['primary'], alpha=0.8)
    ax.set_title('P95 absolute error across models')
    ax.set_xlabel('Model')
    ax.set_ylabel('Absolute error (MPa)')
    fig.tight_layout()
    return fig, ax


def plot_p95_abs_error_hbar(metrics_df, palette=None):
    '''
    Horizontal bar plot of p95 absolute error by model.

    Expects columns in metrics_df:
    - 'model_id', 'p95_abs_error'
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    model_ordered = metrics_df.sort_values(by='p95_abs_error', ascending=False).copy().round(1)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(
        model_ordered['model_id'],
        model_ordered['p95_abs_error'],
        align='center',
        color=palette['primary'],
        alpha=0.65,
    )

    ax.set_title('P95 OOF — Absolute error across models', fontsize=11)
    ax.set_ylabel('Model')
    ax.set_xticks([])

    for model, value in zip(model_ordered['model_id'].values, model_ordered['p95_abs_error'].values):
        ax.text(value - 1.7, model, str(value) + ' MPa', alpha=0.95, color='white', fontsize=12)

    fig.tight_layout()
    return fig, ax


def plot_importance(imp_df, palette=None):
    '''
    Permutation importance bar plots, one panel per model_id.

    Expects columns in imp_df:
    - 'model_id', 'feature', 'importance_mean', 'importance_std'
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    models = list(imp_df['model_id'].unique())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = imp_df[imp_df['model_id'] == model].sort_values('importance_mean')
        color = MODEL_COLORS.get(model, palette['primary'])

        ax.barh(
            g['feature'],
            g['importance_mean'],
            xerr=g['importance_std'],
            capsize=4,
            color=color,
            alpha=0.85,
        )
        ax.set_title(model)

    fig.supxlabel('Permutation importance')
    axes[0].set_ylabel('Feature')
    fig.suptitle('Permutation importance by model')
    fig.tight_layout()
    return fig, axes


def plot_study_window_histogram(df, target_col, palette=None):
    '''
    Histogram of target distribution for the study window.
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(df[target_col], bins=30, color=palette['primary'], alpha=0.7,edgecolor='black')
    ax.set_xlabel(target_col)
    ax.set_ylabel('Count')
    ax.set_title('UTS distribution (study window)')
    fig.tight_layout()
    return fig, ax


def plot_mae_median_cv(fold_summary_df, palette=None):
    '''
    Bar plot of MAE median with IQR/2 error bars.

    Expects columns:
    - 'mae_median', 'mae_iqr'
    Index expected: model_id or model label.
    '''
    if palette is None:
        palette = DEFAULT_PALETTE

    n = len(fold_summary_df.index.unique().to_list())
    fig, ax = plt.subplots(figsize=(n * 2.3, n * 1.7))

    # Keep the original 3-color intention, but sourced from palette
    bar_colors = [palette['neutral'], palette['neutral'], palette['accent']]

    ax.bar(
        fold_summary_df.index,
        fold_summary_df['mae_median'],
        yerr=fold_summary_df['mae_iqr'] / 2,
        capsize=5,
        color=bar_colors
    )

    ax.set_ylabel('MAE (MPa)')
    ax.set_title('Cross-validated MAE (median) with robustness (IQR)', fontsize=11)
    ax.axhline(0, color=palette['neutral'], linewidth=0.8)

    fig.tight_layout()
    return fig, ax

def plot_incremental_deltas(
    delta_df,
    model_col: str = 'model',
    baseline_model: str = 'M0_chem',
    p95_col: str = 'Δ_P95_abs_error',
    mae_col: str = 'Δ_MAE',
):
    df = delta_df[delta_df[model_col] != baseline_model].copy()

    labels = df[model_col].values
    v_p95 = df[p95_col].astype(float).values
    v_mae = df[mae_col].astype(float).values

    x = np.arange(len(labels))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8, 4.5))

    # Metric colors (stable semantics)
    ax.bar(x - width / 2, v_p95, width, color='firebrick', alpha=0.75, label='Δ P95 abs error')
    ax.bar(x + width / 2, v_mae, width, color='green', alpha=0.75, label='Δ MAE')

    ax.axhline(0, linestyle='--', linewidth=1, color='black', alpha=0.5)

    # # Improvement indicator (sign semantics)
    # def _marker(v):
    #     return 'v' if v < 0 else '^'  # down = improvement, up = worse

    # for xi, v in zip(x - width / 2, v_p95):
    #     ax.scatter(xi, v, marker=_marker(v), s=55, color='black', zorder=3,alpha=0.8)

    # for xi, v in zip(x + width / 2, v_mae):
    #     ax.scatter(xi, v, marker=_marker(v), s=55, color='black', zorder=3,alpha=0.8)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel('Δ (MPa)')
    ax.set_title('Incremental impact of added variables on risk (P95) and average error', fontsize=10)
    ax.legend(frameon=False)

    # # Tiny key for the markers (no extra legend handles)
    # ax.text(
    #     0.98, 0.98,
    #     '▼ improvement (Δ < 0)   ▲ worse (Δ > 0)',
    #     transform=ax.transAxes,
    #     ha='right',
    #     va='top',
    #     fontsize=8,
    #     color='#333333',
    #     alpha=0.9,
    # )

    fig.tight_layout()
    return fig, ax

def compare_error_distributions(
    screening_results: dict,
    models: list[str],
    residual_col: str = 'residual',
):
    '''
    Compare absolute error distributions for multiple models using screening_results.

    Expects:
      screening_results[model_key]['oof_df'][residual_col]
    '''
    fig, ax = plt.subplots(figsize=(10, 5))

    for model in models:
        abs_error = (
            screening_results[model]['oof_df'][residual_col]
            .abs()
            .values
        )

        ax.hist(
            abs_error,
            bins=30,
            alpha=0.6,
            histtype='step',
            linewidth=2,
            label=model,
        )

        ax.axvline(
            abs_error.mean(),
            linestyle='--',
            linewidth=1,
            alpha=0.7,
            label=f'{model} Mean: {abs_error.mean():.2f} MPa',
        )

    ax.set_xlabel('Absolute Error (MPa)')
    ax.set_ylabel('Frequency')
    ax.set_title('Error Distribution Comparison')
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    fig.tight_layout()
    return fig, ax

def plot_hexbin_feature_domain(
    df,
    feature_list,
    coverage: int = 90
):
    '''
    Hexbin density plot for a 2D feature domain with symmetric coverage bounds.

    Parameters
    ----------
    df : pd.DataFrame
        Source dataframe.
    feature_list : list[str] | tuple[str, str]
        Exactly two numeric feature names, e.g. ['mg', 'mn'].
    coverage : int
        Central coverage percentage (e.g. 90 → p05–p95).
    show : bool
        If True, calls plt.show().

    Returns
    -------
    fig, ax
    '''
    if feature_list is None or len(feature_list) != 2:
        raise ValueError('feature_list must contain exactly 2 feature names, e.g. ["mg", "mn"].')

    x_col, y_col = feature_list
    if x_col not in df.columns or y_col not in df.columns:
        missing = [c for c in (x_col, y_col) if c not in df.columns]
        raise KeyError(f'Missing columns in df: {missing}')

    df_features = df[[x_col, y_col]].dropna().astype(float)

    # Coverage → quantiles
    tail = (100 - coverage) / 2 / 100
    q_low, q_high = tail, 1 - tail

    with plt.style.context('ggplot'):
        fig, ax = plt.subplots(figsize=(7, 6))

        # Fixed hexbin styling
        hb = ax.hexbin(
            df_features[x_col],
            df_features[y_col],
            gridsize=20,
            cmap='YlOrRd',
            mincnt=1,
        )
        cbar = fig.colorbar(hb, ax=ax)
        cbar.set_label('N observations', fontsize=10)

        # Quantile bounds
        x_low, x_high = df_features[x_col].quantile([q_low, q_high]).values
        y_low, y_high = df_features[y_col].quantile([q_low, q_high]).values

        ax.axvline(x_low, color='blue', linestyle=':', linewidth=1.5, alpha=0.7)
        ax.axvline(x_high, color='blue', linestyle=':', linewidth=1.5, alpha=0.7)
        ax.axhline(y_low, color='blue', linestyle=':', linewidth=1.5, alpha=0.7)
        ax.axhline(y_high, color='blue', linestyle=':', linewidth=1.5, alpha=0.7)

        # Labels and title (fixed convention)
        ax.set_xlabel(f'{x_col} (%)', fontsize=11)
        ax.set_ylabel(f'{y_col} (%)', fontsize=11)
        ax.set_title(
            f'Chemistry Domain Coverage (p{int(q_low*100):02d}-p{int(q_high*100):02d} bounds)',
            fontsize=12
        )

        plt.tight_layout()

    return fig, ax

def plot_oof_residual_quantiles(
    oof_df: pd.DataFrame,
    model_id: str | None = None,
    percentiles: tuple[int, int, int] = (50, 90, 95),
    bins: int = 40,
    unit: str = 'MPa',
    kde: bool = False,
):
    '''
    Residual distribution with highlighted quantiles

    Plots the distribution of absolute OOF residuals and highlights p50, p90, p95.
    '''
    df = oof_df.copy()
    if model_id is not None:
        if 'model_id' not in df.columns:
            raise KeyError('model_id was provided but "model_id" column is missing in oof_df.')
        df = df[df['model_id'] == model_id].copy()

    if not {'y_true', 'y_pred'}.issubset(df.columns):
        raise KeyError('oof_df must contain columns: "y_true", "y_pred".')

    abs_residuals = (df['y_true'] - df['y_pred']).abs().dropna()

    # Quantiles
    q = {p: float(abs_residuals.quantile(p / 100)) for p in percentiles}

    # Fixed semantic color mapping
    quantile_colors = {
        percentiles[0]: 'green',
        percentiles[1]: 'orange',
        percentiles[2]: 'red',
    }

    with plt.style.context('ggplot'):
        fig, ax = plt.subplots(figsize=(8, 5))

        # Histogram (density so KDE overlays cleanly)
        ax.hist(abs_residuals, bins=bins, alpha=0.6, color='steelblue', edgecolor='black')

        # Optional KDE overlay (no seaborn dependency; uses gaussian approximation if available)
        if kde and len(abs_residuals) >= 10:
            try:
                from scipy.stats import gaussian_kde  # optional dependency

                xs = np.linspace(abs_residuals.min(), abs_residuals.max(), 300)
                kde_est = gaussian_kde(abs_residuals.values)
                ax.plot(xs, kde_est(xs), linewidth=2, label='KDE')
            except Exception:
                # If scipy isn't available, silently skip KDE to keep the notebook robust
                pass

        # Percentile lines
        for p in percentiles:
            ax.axvline(
                q[p],
                color=quantile_colors[p],
                linestyle='--',
                linewidth = 2 if p == max(percentiles) else 1.5,
                label=f'p{p} = {q[p]:.2f} {unit}',
                alpha=0.70
            )

        ax.set_xlabel(f'Absolute OOF Residual ({unit})', fontsize=11)
        ax.set_ylabel('Frequency', fontsize=11)

        model_tag = f' ({model_id})' if model_id else ''
        ax.set_title(
            f'Residual distribution with highlighted quantiles{model_tag}',
            fontsize=12
        )

        ax.legend(loc='upper right', fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()

    return fig, ax