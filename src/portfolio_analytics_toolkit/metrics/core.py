from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def mae(y_true, y_pred) -> float:
    '''
    Mean Absolute Error.
    '''
    y_test = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_pred, dtype=float)

    if y_test.size == 0:
        raise ValueError('y_true is empty')
    if y_test.shape != y_hat.shape:
        raise ValueError('y_true and y_pred must have the same shape')

    return float(np.mean(np.abs(y_test - y_hat)))


def p95_abs_error(y_true, y_pred) -> float:
    '''
    95th percentile of absolute error.
    '''
    y_test = np.asarray(y_true, dtype=float)
    y_hat = np.asarray(y_pred, dtype=float)

    if y_test.size == 0:
        raise ValueError('y_true is empty')
    if y_test.shape != y_hat.shape:
        raise ValueError('y_true and y_pred must have the same shape')

    abs_err = np.abs(y_test - y_hat)
    return float(np.quantile(abs_err, 0.95))

def iqr(x) -> float:
    '''
    Interquartile range (Q75 - Q25).
    '''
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
    - 'r2'
    - 'rmse'

    Values are rounded to 2 decimals for reporting.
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
        y_test = g['y_true'].to_numpy(dtype=float)
        y_hat = g['y_pred'].to_numpy(dtype=float)

        rows.append({
            'model_id': model_id,
            'n': int(len(g)),
            'mae': mae(y_test, y_hat),
            'rmse': mean_squared_error(y_test, y_hat) ** 0.5,
            'r2': r2_score(y_test, y_hat),
            'p95_abs_error': p95_abs_error(y_test, y_hat),
        })
    out = pd.DataFrame(rows).sort_values('mae').reset_index(drop=True).round(2)

    return out

def q_summary(s: pd.Series) -> pd.Series:
    '''
    Compact distribution summary for a numeric Series.

    Returns: min, p01, p50, p99, max.
    '''
    return pd.Series({
        'min': s.min(),
        'p01': s.quantile(0.01),
        'p50': s.quantile(0.50),
        'p99': s.quantile(0.99),
        'max': s.max(),
    })


