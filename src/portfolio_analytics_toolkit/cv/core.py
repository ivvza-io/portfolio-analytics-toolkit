from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def build_oof_predictions(
    df: pd.DataFrame,
    models: Dict[str, object],
    feature_cols: Sequence[str],
    target_col: str,
    group_col: str,
    n_splits: int = 5,
) -> pd.DataFrame:
    '''
    Build out-of-fold predictions using GroupKFold for one or multiple sklearn-like models.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataset containing features, target, and group column.
    models : dict[str, estimator]
        Mapping of model_id -> sklearn estimator (must support fit/predict).
    feature_cols : Sequence[str]
        Feature columns to use.
    target_col : str
        Target column name.
    group_col : str
        Group column name (e.g., heat identifier).
    n_splits : int
        Number of GroupKFold splits.

    Returns
    -------
    pd.DataFrame
        Standard OOF dataframe with columns:
        - 'fold'
        - 'group_id'
        - 'y_true'
        - 'y_pred'
        - 'residual'  (y_true - y_pred)
        - 'model_id'
    '''
    if not isinstance(models, dict) or len(models) == 0:
        raise ValueError('models must be a non-empty dict of model_id -> estimator')

    if feature_cols is None or len(list(feature_cols)) == 0:
        raise ValueError('feature_cols must be a non-empty list of column names')

    if n_splits < 2:
        raise ValueError('n_splits must be >= 2')

    feature_cols = list(feature_cols)

    required = set(feature_cols + [target_col, group_col])
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f'missing required columns in df: {sorted(missing)}')

    d = df.dropna(subset=feature_cols + [target_col, group_col]).copy()
    if len(d) == 0:
        raise ValueError('no rows left after dropping NaNs for required columns')

    n_groups = d[group_col].nunique()
    if n_groups < n_splits:
        raise ValueError(
            f'not enough unique groups for GroupKFold: n_groups={n_groups}, n_splits={n_splits}'
        )

    X = d[feature_cols]
    y = d[target_col].astype(float)
    groups = d[group_col].astype(str)

    cv = GroupKFold(n_splits=n_splits)

    out_parts = []

    for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, groups), start=1):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]
        g_te = groups.iloc[test_idx]

        for model_id, est in models.items():
            m = clone(est)
            m.fit(X_train, y_train)
            y_pred = m.predict(X_test)

            y_pred = np.asarray(y_pred, dtype=float)
            y_true = y_test.to_numpy(dtype=float)

            if y_pred.shape != y_true.shape:
                raise ValueError(
                    f'prediction shape mismatch for model_id={model_id}: '
                    f'y_pred shape={y_pred.shape}, y_true shape={y_true.shape}'
                )

            residual = y_true - y_pred

            out_parts.append(pd.DataFrame({
                'fold': int(fold_idx),
                'group_id': g_te.to_numpy(),
                'y_true': y_true,
                'y_pred': y_pred,
                'residual': residual,
                'model_id': str(model_id),
            }))

    oof_df = pd.concat(out_parts, ignore_index=True)
    oof_df = oof_df.sort_values(['model_id', 'fold']).reset_index(drop=True)

    return oof_df


def summarize_folds(oof_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Summarize GroupKFold splits based on an OOF dataframe.

    Expects columns in oof_df:
    - 'fold', 'group_id'

    Returns
    -------
    pd.DataFrame with columns:
    - 'fold'
    - 'val_heats'
    - 'val_rows'
    '''
    overview = (
        oof_df
        .groupby('fold', dropna=False)
        .agg(
            val_heats=('group_id', 'nunique'),
            val_rows=('group_id', 'size'),
        )
        .reset_index()
        .sort_values('fold')
        .reset_index(drop=True)
    )

    return overview


def metrics_by_fold(oof_df: pd.DataFrame) -> pd.DataFrame:
    '''
    Compute fold-level metrics from an OOF dataframe.

    Expects columns in oof_df:
    - 'fold', 'model_id', 'y_true', 'y_pred'

    Returns
    -------
    pd.DataFrame with columns:
    - 'fold', 'model_id', 'mae', 'rmse', 'r2', 'p95_abs_error'
    '''
    rows = []

    for (fold, model_id), g in oof_df.groupby(['fold', 'model_id'], dropna=False):
        y_true = g['y_true'].to_numpy(dtype=float)
        y_pred = g['y_pred'].to_numpy(dtype=float)

        rows.append({
            'fold': int(fold),
            'model_id': str(model_id),
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': mean_squared_error(y_true, y_pred) ** 0.5,
            'r2': r2_score(y_true, y_pred),
            'p95_abs_error': float(np.quantile(np.abs(y_true - y_pred), 0.95)),
        })

    out = pd.DataFrame(rows).sort_values(['model_id', 'fold']).reset_index(drop=True)
    return out
