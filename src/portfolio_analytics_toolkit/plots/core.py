from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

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

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharex=True, sharey=True)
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

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df[target_col], bins=30, color=palette['primary'], alpha=0.8)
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