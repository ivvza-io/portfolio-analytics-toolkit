from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def build_2d_prediction_grid(
    df: pd.DataFrame,
    feature_cols: list,
    percentile_bounds: tuple = (0.05, 0.95),
    grid_points: int = 200
) -> tuple:
    '''
    Build 2D prediction grid for contour mapping (design maps, surfaces).
    
    Used in SC05 for generating chemistry design map grids.
    
    Parameters
    ----------
    df : pd.DataFrame
        Data to extract domain from
    feature_cols : list of str
        Two feature columns [x_col, y_col]
    percentile_bounds : tuple, default (0.05, 0.95)
        Percentile bounds (p_low, p_high) for domain
    grid_points : int, default 200
        Resolution per dimension (200x200 = 40k points)
    
    Returns
    -------
    tuple
        (grid_df, X_meshgrid, Y_meshgrid, bounds_dict)
        
        - grid_df: pd.DataFrame with [col1, col2] for prediction
        - X_meshgrid, Y_meshgrid: np.ndarray (200x200) for plotting
        - bounds_dict: {'x': (min, max), 'y': (min, max)}
    
    Examples
    --------
    >>> grid_df, MG, MN, bounds = build_2d_prediction_grid(
    ...     df, feature_cols=['mg', 'mn'],
    ...     percentile_bounds=(0.05, 0.95),
    ...     grid_points=200
    ... )
    >>> yhat = model.predict(grid_df).reshape(MG.shape)
    >>> plt.contourf(MG, MN, yhat)
    '''
    
    assert len(feature_cols) == 2, 'Must provide exactly 2 feature columns'
    
    x_col, y_col = feature_cols
    
    # Extract domain from data
    x_p_low, x_p_high = df[x_col].quantile(percentile_bounds)
    y_p_low, y_p_high = df[y_col].quantile(percentile_bounds)
    
    # Create grid
    x_grid = np.linspace(x_p_low, x_p_high, grid_points)
    y_grid = np.linspace(y_p_low, y_p_high, grid_points)
    
    X_mesh, Y_mesh = np.meshgrid(x_grid, y_grid)
    
    # DataFrame for predictions
    grid_df = pd.DataFrame({
        x_col: X_mesh.ravel(),
        y_col: Y_mesh.ravel()
    })[feature_cols]
    
    bounds = {
        'x': (x_p_low, x_p_high),
        'y': (y_p_low, y_p_high)
    }
    
    return grid_df, X_mesh, Y_mesh, bounds