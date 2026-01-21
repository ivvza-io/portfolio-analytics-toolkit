from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def mae(y_true, y_pred) -> float:
    '''
    Mean Absolute Error.
    '''
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if yt.size == 0:
        raise ValueError('y_true is empty')
    if yt.shape != yp.shape:
        raise ValueError('y_true and y_pred must have the same shape')

    return float(np.mean(np.abs(yt - yp)))


def p95_abs_error(y_true, y_pred) -> float:
    '''
    95th percentile of absolute error.
    '''
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    if yt.size == 0:
        raise ValueError('y_true is empty')
    if yt.shape != yp.shape:
        raise ValueError('y_true and y_pred must have the same shape')

    abs_err = np.abs(yt - yp)
    return float(np.quantile(abs_err, 0.95))

# Compact summary (median + IQR)
def iqr(x):
    return np.percentile(x, 75) - np.percentile(x, 25)

def metrics_from_oof(oof_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Compute standard metrics from an out-of-fold (OOF) dataframe.

    Expected columns:
    - 'y_true'
    - 'y_pred'
    Optional:
    - 'model_id' (if absent, all rows are treated as a single model)

    Returns
    -------
    pd.DataFrame with columns:
    - 'model_id'
    - 'n'
    - 'mae'
    - 'p95_abs_error'
    '''
    required = {'y_true', 'y_pred'}
    missing = required.difference(oof_df.columns)
    if missing:
        raise ValueError(f'missing required columns in oof_df: {sorted(missing)}')

    df = oof_df.copy()

    if 'model_id' not in df.columns:
        df['model_id'] = 'single_model'

    rows = []
    for model_id, g in df.groupby('model_id', dropna=False):
        yt = g['y_true'].to_numpy(dtype=float)
        yp = g['y_pred'].to_numpy(dtype=float)

        rows.append({
            'model_id': model_id,
            'n': int(len(g)),
            'mae': mean_absolute_error(yt, yp),
            'rmse': mean_squared_error(yt, yp) ** 0.5,
            'r2': r2_score(yt, yp),
            'p95_abs_error': p95_abs_error(yt, yp),
        })
    out = pd.DataFrame(rows).sort_values('mae').reset_index(drop=True).round(2)

    return out

def q_summary(s: pd.Series) -> pd.Series:
    return pd.Series({
        'min': s.min(),
        'p01': s.quantile(0.01),
        'p50': s.quantile(0.50),
        'p99': s.quantile(0.99),
        'max': s.max(),
    })


