from __future__ import annotations

import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance


def compute_permutation_importance(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    models_dict: dict,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    '''
    Compute permutation importance for each model on the provided dataset.

    Notes:
    - Models are fit on the full dataset (in-sample).
    - Permutation importance is computed on the same X, y used for fitting.
    - Intended as a sensitivity / screening check (not a generalization estimate).

    Returns a tidy dataframe with:
    - 'model_id', 'feature', 'importance_mean', 'importance_std'
    '''
    X = df[feature_cols]
    y = df[target_col].astype(float)

    rows = []

    for model_name, model in models_dict.items():
        model.fit(X, y)

        perm = permutation_importance(
            model,
            X,
            y,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1,
        )

        for feature, mean, std in zip(
            X.columns,
            perm.importances_mean,
            perm.importances_std,
        ):
            rows.append({
                'model_id': model_name,
                'feature': feature,
                'importance_mean': mean,
                'importance_std': std,
            })

    return pd.DataFrame(rows).round(3)


def importance_by_fold(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    group_col: str,
    models_dict: dict,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    '''
    Permutation importance stability check by fold (GroupKFold).

    Notes:
    - Each model is fit on the training split for each fold.
    - Permutation importance is computed on the training split (in-sample for that fold).
      This is intended as a stability diagnostic, not a generalization estimate.

    Returns a tidy dataframe with:
    - 'fold', 'model_id', 'feature', 'importance_mean', 'importance_std'
    '''
    cv = GroupKFold(n_splits=n_splits)

    X = df[feature_cols]
    y = df[target_col].astype(float)
    groups = df[group_col].astype(str)

    rows = []

    for model_name, model in models_dict.items():
        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            model.fit(X_train, y_train)

            perm = permutation_importance(
                model,
                X_train,
                y_train,
                n_repeats=n_repeats,
                random_state=random_state + fold,
                n_jobs=-1,
            )

            for feature, mean, std in zip(
                X.columns,
                perm.importances_mean,
                perm.importances_std,
            ):
                rows.append({
                    'fold': fold,
                    'model_id': model_name,
                    'feature': feature,
                    'importance_mean': mean,
                    'importance_std': std,
                })

    return pd.DataFrame(rows).round(3)
