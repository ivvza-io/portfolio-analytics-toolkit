from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import numpy as np
from portfolio_analytics_toolkit.style.palette import DEFAULT_PALETTE


def plot_actual_vs_predicted(oof_df, models_dict):
    '''
    Actual vs predicted scatter plots (OOF), one panel per model_id.

    Expects columns in oof_df:
    - 'model_id', 'y_true', 'y_pred'
    '''
    models = list(models_dict.keys())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df['model_id'] == model]

        ax.scatter(g['y_true'], g['y_pred'], alpha=0.6,color=DEFAULT_PALETTE['primary'])
        lo, hi = g['y_true'].min(), g['y_true'].max()

        ax.plot([lo, hi], [lo, hi])
        ax.set_title(f'Actual vs Predicted (OOF) — {model}')
        ax.set_xlabel('Actual UTS (MPa)')
        ax.set_ylabel('Predicted UTS (MPa)')

    fig.tight_layout()
    return fig, axes


def plot_residual_hist(oof_df, models_dict):
    '''
    Residual histograms (OOF), one panel per model_id.

    Expects columns in oof_df:
    - 'model_id', 'residual'
    '''
    models = list(models_dict.keys())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5), sharex=True, sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df['model_id'] == model]

        ax.hist(g['residual'], bins=30)
        ax.set_title(f'Residual distribution — {model}')
        ax.set_xlabel('Residual (MPa)')
        ax.set_ylabel('Count')
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.grid(which='minor', linestyle='--')

    fig.tight_layout()
    return fig, axes


def plot_p95_abs_error(metrics_df):
    '''
    Bar plot of p95 absolute error by model.

    Expects columns in metrics_df:
    - 'model_id', 'p95_abs_error'
    '''
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.bar(metrics_df['model_id'], metrics_df['p95_abs_error'])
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


def plot_importance(imp_df):
    '''
    Permutation importance bar plots, one panel per model_id.

    Expects columns in imp_df:
    - 'model_id', 'feature', 'importance_mean', 'importance_std'
    '''
    models = list(imp_df['model_id'].unique())
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5.5), sharey=True)
    axes = np.atleast_1d(axes)

    for ax, model in zip(axes, models):
        g = imp_df[imp_df['model_id'] == model].sort_values('importance_mean')
        ax.barh(
            g['feature'],
            g['importance_mean'],
            xerr=g['importance_std'],
            capsize=4
        )
        ax.set_title(model)

    fig.supxlabel('Permutation importance')
    axes[0].set_ylabel('Feature')
    fig.suptitle('Permutation importance by model')
    fig.tight_layout()
    return fig, axes


def plot_study_window_histogram(df, target_col):
    '''
    Histogram of target distribution for the study window.
    '''
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(df[target_col], bins=30)
    ax.set_xlabel(target_col)
    ax.set_ylabel('Count')
    ax.set_title('UTS distribution (study window)')
    fig.tight_layout()
    return fig, ax


def plot_mae_median_cv(fold_summary_df):
    '''
    Bar plot of MAE median with IQR/2 error bars.

    Expects columns:
    - 'mae_median', 'mae_iqr'
    Index expected: model_id or model label.
    '''
    n = len(fold_summary_df.index.unique().to_list())
    fig, ax = plt.subplots(figsize=(n * 2.3, n * 1.7))

    bar_colors = ['slategray', 'slategray', 'indianred']

    ax.bar(
        fold_summary_df.index,
        fold_summary_df['mae_median'],
        yerr=fold_summary_df['mae_iqr'] / 2,
        capsize=5,
        color=bar_colors
    )

    ax.set_ylabel('MAE (MPa)')
    ax.set_title('Cross-validated MAE (median) with robustness (IQR)', fontsize=11)
    ax.axhline(0, color='black', linewidth=0.8)

    fig.tight_layout()
    return fig, ax