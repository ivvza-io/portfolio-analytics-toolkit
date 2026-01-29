import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def plot_uncertainty_band(
    oof_predictions_df: pd.DataFrame,
    uncertainty_margin: float,
    figsize: tuple = (10, 5.5),
    title: str = 'Uncertainty Band Validation (OOF)',
    show_coverage: bool = False
) -> tuple:
    '''
    Plot OOF prediction band (validation of uncertainty margin).

    If show_coverage=True:
    - Points within ±q are highlighted
    - Points outside ±q are muted
    - Coverage count and percentage are shown in the bottom-right corner
    '''
    oof_df = oof_predictions_df.copy()

    required = {'y_true', 'y_pred'}
    if not required.issubset(oof_df.columns):
        missing = required - set(oof_df.columns)
        raise KeyError(f'Missing required columns: {sorted(missing)}')

    oof_df = oof_df.dropna(subset=['y_true', 'y_pred'])

    y_pred = oof_df['y_pred'].astype(float).values
    y_true = oof_df['y_true'].astype(float).values

    order = np.argsort(y_pred)
    y_pred_sorted = y_pred[order]
    y_true_sorted = y_true[order]

    abs_residuals = np.abs(y_true - y_pred)
    inside_mask = abs_residuals <= uncertainty_margin

    n_total = len(abs_residuals)
    n_in = int(np.sum(inside_mask))
    pct_in = 100.0 * n_in / n_total if n_total > 0 else np.nan

    fig, ax = plt.subplots(figsize=figsize)

    # Scatter points
    if show_coverage:
        ax.scatter(
            y_pred_sorted[~inside_mask[order]],
            y_true_sorted[~inside_mask[order]],
            alpha=0.25,
            s=20,
            color='gray',
            label='Outside ±q'
        )
        ax.scatter(
            y_pred_sorted[inside_mask[order]],
            y_true_sorted[inside_mask[order]],
            alpha=0.5,
            s=20,
            color='#d62728',
            label='Inside ±q'
        )
    else:
        ax.scatter(
            y_pred_sorted,
            y_true_sorted,
            alpha=0.4,
            s=20,
            color='#d62728',
            label='OOF points (y vs ŷ)'
        )

    # Perfect prediction line
    lo, hi = float(np.min(y_pred_sorted)), float(np.max(y_pred_sorted))
    ax.plot(
        [lo, hi],
        [lo, hi],
        ls='--',
        linewidth=1.5,
        color='black',
        label='Perfect prediction (y = ŷ)'
    )

    # Uncertainty band
    lower_band = y_pred_sorted - uncertainty_margin
    upper_band = y_pred_sorted + uncertainty_margin

    ax.plot(
        y_pred_sorted,
        lower_band,
        ls='--',
        linewidth=1.5,
        color='#ff7f0e',
        label=f'Lower: ŷ - q (q={uncertainty_margin:.1f})'
    )
    ax.plot(
        y_pred_sorted,
        upper_band,
        ls='--',
        linewidth=1.5,
        color='#1f77b4',
        label='Upper: ŷ + q'
    )
    ax.fill_between(y_pred_sorted, lower_band, upper_band, alpha=0.1, color='gray')

    # Coverage text (bottom-right corner)
    if show_coverage:
        ax.text(
            0.98,
            0.02,
            f'Within ±q: {n_in}/{n_total} ({pct_in:.0f}%)',
            transform=ax.transAxes,
            ha='right',
            va='bottom',
            fontsize=10,
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
        )

    ax.set_xlabel('Predicted UTS [Mpa] (ŷ)', fontsize=12)
    ax.set_ylabel('Actual UTS [Mpa] (y)', fontsize=12)
    ax.set_title(title, fontsize=11)
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    return fig, ax
