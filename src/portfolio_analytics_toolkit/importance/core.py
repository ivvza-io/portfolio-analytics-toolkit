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

'''
feature importance stability check by fold
'''

def importance_by_fold(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    group_col: str,
    models_dict: dict,
    n_splits: int = 5,
    n_repeats: int = 10,
    random_state: int = 42,
):
    cv = GroupKFold(n_splits=n_splits)
    X = df[feature_cols]
    y = df[target_col].astype(float)
    groups = df[group_col].astype(str)

    fold_imps = []
    for model_name, model in models_dict.items():

        for fold, (train_idx, val_idx) in enumerate(cv.split(X, y, groups), start=1):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            model.fit(X_train, y_train)

            perm = permutation_importance(
                model,
                X_train,
                y_train,
                n_repeats=5,
                random_state=42 + fold,
                n_jobs=-1
            )

            for feature, mean, std in zip(
            X.columns,
            perm.importances_mean,
            perm.importances_std,
            ):
                fold_imps.append({
                    'fold':fold,
                    'model_id': model_name,
                    'feature': feature,
                    'importance_mean': mean,
                    'importance_std': std,
                })

    return pd.DataFrame(fold_imps).pivot(index=['model_id','feature'], columns='fold', values='importance_mean').round(2)
