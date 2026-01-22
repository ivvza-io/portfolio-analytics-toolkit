from __future__ import annotations

import numpy as np


def compute_q(
    residuals,
    alpha: float,
    use_abs_error: bool = True,
) -> float:
    '''
    Compute a conservative error margin based on empirical residuals.

    Parameters
    ----------
    residuals : array-like
        Prediction residuals defined as (y_true - y_pred).
    alpha : float
        Significance level. For example, alpha=0.10 yields a
        conservative margin covering approximately 90% of historical errors.
    use_abs_error : bool, default True
        If True, compute the quantile on absolute residuals.
        If False, compute the quantile on signed residuals.

    Returns
    -------
    q : float
        Empirical quantile of the residual distribution representing
        a conservative uncertainty margin.
    '''
    if not 0 < alpha < 1:
        raise ValueError('alpha must be between 0 and 1')

    r = np.asarray(residuals, dtype=float)

    if r.size == 0:
        raise ValueError('residuals array is empty')

    if use_abs_error:
        r = np.abs(r)
        q = np.quantile(r, 1 - alpha)
    else:
        q = np.quantile(r, 1 - alpha)

    return float(q)
