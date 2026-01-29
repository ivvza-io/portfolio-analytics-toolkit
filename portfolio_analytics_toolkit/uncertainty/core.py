from __future__ import annotations

import numpy as np


def calculate_uncertainty_margin(
    oof_df: pd.DataFrame,
    coverage_alpha: float = 0.10,
    model_id: str = None
) -> float:
    '''
    Calculate global uncertainty margin from OOF residuals.
    
    q = Quantile_{1-α}(|y - ŷ_OOF|)
    
    Parameters
    ----------
    oof_df : pd.DataFrame
        Out-of-fold predictions (columns: 'y_true', 'y_pred', 'model_id' optional)
    coverage_alpha : float, default 0.10
        Coverage level: 1-alpha = coverage (default 0.10 → 90% coverage)
    model_id : str, optional
        Filter to specific model if column 'model_id' exists
    
    Returns
    -------
    float
        Uncertainty margin q (e.g., 7.5 for ±7.5 units)
    
    Examples
    --------
    >>> q_ridge = calculate_uncertainty_margin(
    ...     oof_df[oof_df['model_id'] == 'ridge'],
    ...     coverage_alpha=0.10
    ... )
    >>> # q_ridge ≈ 7.5
    '''
    
    if model_id is not None:
        oof_filtered = oof_df[oof_df['model_id'] == model_id].copy()
    else:
        oof_filtered = oof_df.copy()
    
    abs_residuals = np.abs(oof_filtered['y_true'] - oof_filtered['y_pred'])
    q = float(np.quantile(abs_residuals, 1 - coverage_alpha))
    
    return q

def build_robust_region_mask(
    predictions: np.ndarray,
    uncertainty_margin: float,
    target_threshold: float
) -> np.ndarray:
    """
    Build binary robust region mask (go/no-go decision).
    
    Robust(x) = 𝟙[ŷ_lower(x) ≥ target]
    
    Parameters
    ----------
    predictions : np.ndarray
        Point predictions (shape: any)
    uncertainty_margin : float
        Conservative margin q (e.g., 7.5 for ±7.5 MPa)
    target_threshold : float
        Target value (e.g., 120 MPa)
    
    Returns
    -------
    np.ndarray (bool, same shape as predictions)
        True where robust (lower_bound ≥ target), False otherwise
    
    Examples
    --------
    >>> yhat = model.predict(grid_df).reshape((200, 200))
    >>> robust_mask = build_robust_region_mask(
    ...     predictions=yhat,
    ...     uncertainty_margin=7.5,
    ...     target_threshold=120
    ... )
    >>> plt.contourf(MG, MN, robust_mask)
    """
    
    y_lower = predictions - uncertainty_margin
    robust_mask = y_lower >= target_threshold
    
    return robust_mask