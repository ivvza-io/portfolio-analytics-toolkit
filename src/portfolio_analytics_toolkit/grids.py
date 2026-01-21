from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def make_design_grid(
    x_col: str,
    x_min: float,
    x_max: float,
    x_n: int,
    y_col: str,
    y_min: float,
    y_max: float,
    y_n: int,
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    '''
    Build a 2D design grid for contour maps and model inference.

    Returns
    -------
    grid_df : pd.DataFrame
        Flat dataframe with columns [x_col, y_col] of size (x_n * y_n).
        This is intended to be passed into model.predict(grid_df[feature_cols]).
    X : np.ndarray
        Meshgrid matrix for x-axis (shape: y_n x x_n).
    Y : np.ndarray
        Meshgrid matrix for y-axis (shape: y_n x x_n).
    '''
    if x_n < 2 or y_n < 2:
        raise ValueError('x_n and y_n must be >= 2')
    if x_min >= x_max:
        raise ValueError('x_min must be < x_max')
    if y_min >= y_max:
        raise ValueError('y_min must be < y_max')

    x = np.linspace(float(x_min), float(x_max), int(x_n))
    y = np.linspace(float(y_min), float(y_max), int(y_n))

    X, Y = np.meshgrid(x, y)

    grid_df = pd.DataFrame({
        x_col: X.ravel(),
        y_col: Y.ravel(),
    })

    return grid_df, X, Y
