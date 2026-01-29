import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

def plot_mean_surface(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    mean_surface: np.ndarray,
    levels_val: int = 15,
    x_label: str = 'X',
    y_label: str = 'Y',
    cbar_label: str = 'Mean Value',
    title: str = 'Mean Surface',
    figsize: tuple = (7, 6),
    show_grid: bool = False
) -> tuple:
    """
    Plot mean (p50) prediction surface.

    Parameters
    ----------
    X_mesh, Y_mesh : np.ndarray
        Meshgrids from build_2d_prediction_grid()
    mean_surface : np.ndarray
        Mean / nominal prediction surface
    levels_val : int, default 15
        Number of contour levels
    x_label, y_label : str
        Axis labels
    cbar_label : str
        Colorbar label
    title : str
        Plot title
    figsize : tuple, default (7, 6)
        Figure size

    Returns
    -------
    tuple (fig, ax)
        matplotlib figure and axis
    """
    fig, ax = plt.subplots(figsize=figsize)

    cs = ax.contourf(
        X_mesh,
        Y_mesh,
        mean_surface,
        levels=levels_val,
        cmap='viridis'
    )

    cbar = plt.colorbar(cs, ax=ax)
    cbar.set_label(cbar_label, fontsize=10)

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(title, fontsize=11)

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if show_grid:
        ax.set_axisbelow(False)
        ax.grid(
        True,
        color='black',
        linestyle=':',
        linewidth=0.65,
        which='major',
        alpha=0.5
    )

    plt.tight_layout()
    return fig, ax

def plot_lower_bound_surface(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    lower_bound_surface: np.ndarray,
    target_value: float,
    uncertainty_margin: float,
    levels_val: int = 15,
    x_label: str = 'X',
    y_label: str = 'Y',
    figsize: tuple = (7, 6),
    show_grid: bool = False
) -> tuple:
    """
    Plot conservative lower-bound strength surface with target contour.

    Parameters
    ----------
    X_mesh, Y_mesh : np.ndarray
        Meshgrids from build_2d_prediction_grid()
    lower_bound_surface : np.ndarray
        Conservative lower-bound prediction surface
    target_value : float
        Target reference value (UTS)
    uncertainty_margin : float
        Uncertainty margin q used to compute the lower bound
    levels_val : int, default 15
        Number of contour levels
    x_label, y_label : str
        Axis labels
    figsize : tuple, default (7, 6)
        Figure size

    Returns
    -------
    tuple (fig, ax)
        matplotlib figure and axis
    """
    fig, ax = plt.subplots(figsize=figsize)

    cs = ax.contourf(
        X_mesh,
        Y_mesh,
        lower_bound_surface,
        levels=levels_val,
        cmap='RdYlGn'
    )

    cbar = plt.colorbar(cs, ax=ax)
    cbar.set_label('Conservative Lower Bound (MPa)', fontsize=10)

    # Target contour
    ax.contour(
        X_mesh,
        Y_mesh,
        lower_bound_surface,
        levels=[target_value],
        colors='red',
        linewidths=2.5
    )

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(
        f'Lower-Bound Strength Surface (q = {uncertainty_margin:.2f} MPa)\n'
        f'Target UTS = {target_value} MPa',
        fontsize=11,
    )

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if show_grid:
        ax.set_axisbelow(False)
        ax.grid(
            True,
            color='black',
            linestyle=':',
            linewidth=0.65,
            which='major',
            alpha=0.5
        )

    plt.tight_layout()
    return fig, ax

def plot_risk_zone_map(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    risk_zones: np.ndarray,
    target_value: float,
    x_label: str = 'X',
    y_label: str = 'Y',
    figsize: tuple = (7, 6),
    show_grid: bool = False
) -> tuple:
    """
    Plot discrete risk-zoned design map.

    Parameters
    ----------
    X_mesh, Y_mesh : np.ndarray
        Meshgrids from build_2d_prediction_grid()
    risk_zones : np.ndarray
        Discrete risk classification grid (e.g. 0=RISK, 1=CAUTION, 2=SAFE)
    target_value : float
        Target reference value (used in title)
    x_label, y_label : str
        Axis labels
    figsize : tuple, default (7, 6)
        Figure size

    Returns
    -------
    tuple (fig, ax)
        matplotlib figure and axis
    """
    fig, ax = plt.subplots(figsize=figsize)

    cf = ax.contourf(
        X_mesh,
        Y_mesh,
        risk_zones,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=['#d62728', '#ff7f0e', '#2ca02c'],
    )

    cbar = plt.colorbar(cf, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(['RISK', 'CAUTION', 'SAFE'])

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(
        f'Risk-Zoned Design Map (Target = {target_value} MPa)',
        fontsize=12,
    )

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if show_grid:
        ax.set_axisbelow(False)
        ax.grid(
            True,
            color='gray',
            linestyle=':',
            linewidth=0.55,
            which='major',
            alpha=0.5,
        )

    plt.tight_layout()
    return fig, ax

def plot_risk_zone_surface(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    risk_zones: np.ndarray,
    nominal_surface: np.ndarray,
    target_value: float,
    delta_target: float = 10,
    x_label: str = 'X',
    y_label: str = 'Y',
    figsize: tuple = (8, 6),
) -> tuple:
    """
    Plot risk zones with overlaid nominal prediction contours.
    """
    fig, ax = plt.subplots(figsize=figsize)

    cf = ax.contourf(
        X_mesh,
        Y_mesh,
        risk_zones,
        levels=[-0.5, 0.5, 1.5, 2.5],
        colors=['#d62728', '#ff7f0e', '#2ca02c'],
        alpha=0.7,
    )

    cs = ax.contour(
        X_mesh,
        Y_mesh,
        nominal_surface,
        levels=[
            target_value - delta_target,
            target_value,
            target_value + delta_target,
        ],
        colors='black',
        linewidths=1.5,
        linestyles=[':', '-', ':'],
        alpha=0.6,
    )
    ax.clabel(cs, inline=True, fontsize=9)

    cbar = plt.colorbar(cf, ax=ax, ticks=[0, 1, 2])
    cbar.ax.set_yticklabels(['RISK', 'CAUTION', 'SAFE'])

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(
        'Impact of Uncertainty: Traditional Targets vs Risk Zones\n'
        '(Black contours = nominal prediction levels)',
        fontsize=11,
    )

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    plt.tight_layout()
    return fig, ax

def plot_model_comparison_surfaces(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    surfaces_dict: dict,
    levels_val: int = 12,
    x_label: str = 'X',
    y_label: str = 'Y',
    figsize: tuple = (12, 5),
    show_grid: bool = False
) -> tuple:
    """
    Side-by-side comparison of lower-bound surfaces (Ridge vs Polynomial, etc).
    
    Parameters
    ----------
    X_mesh, Y_mesh : np.ndarray
        Meshgrids from build_2d_prediction_grid()
    surfaces_dict : dict
        {'model_name': np.ndarray of shape X_mesh.shape,
        Example: {'ridge': y_lower_ridge, 'polynomial': y_lower_poly}
    x_label, y_label : str
        Axis labels
    figsize : tuple, default (12, 5)
        Figure size for subplots
    
    Returns
    -------
    tuple (fig, axes)
        matplotlib figure and array of axes
    
    Examples
    --------
    >>> fig, axes = plot_model_comparison_surfaces(
    MG, MN,
    surfaces_dict={
        'Ridge': y_lower_ridge,
        'Polynomial': y_lower_poly
    },
    x_label='Mg (%)',
    y_label='Mn (%)'
)
    """
    
    n_models = len(surfaces_dict)
    fig, axes = plt.subplots(1, n_models, figsize=figsize)
    
    if n_models == 1:
        axes = [axes]
    
    for ax, (name, surface) in zip(axes, surfaces_dict.items()):
        cs = ax.contourf(X_mesh, Y_mesh, surface, levels=levels_val, cmap='viridis')
        cbar = plt.colorbar(cs, ax=ax)
        cbar.set_label('Lower Bound', fontsize=10)
        
        ax.set_xlabel(x_label, fontsize=11)
        ax.set_ylabel(y_label, fontsize=11)
        ax.set_title(f'{name}', fontsize=11)

        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

        if show_grid:
            ax.set_axisbelow(False)
            ax.grid(True,color='black',linestyle=':',linewidth=0.65,which='major',alpha=0.45)

    fig.suptitle(
        'Model Comparison: Lower-Bound Surfaces',
        fontsize=11
    )
    
    return fig, axes

def plot_robust_region_map(
    X_mesh: np.ndarray,
    Y_mesh: np.ndarray,
    robust_mask: np.ndarray,
    target_value: float,
    x_label: str = 'X',
    y_label: str = 'Y',
    figsize: tuple = (7, 5.5),
    show_grid: bool = False
) -> tuple:
    """
    Plot robust region map based on a boolean robustness mask.

    Parameters
    ----------
    X_mesh, Y_mesh : np.ndarray
        Meshgrids from build_2d_prediction_grid()
    robust_mask : np.ndarray
        Boolean or binary mask indicating robust region (True/1 = robust)
    target_value : float
        Target reference value used to define robustness
    x_label, y_label : str
        Axis labels
    figsize : tuple, default (7, 5.5)
        Figure size

    Returns
    -------
    tuple (fig, ax)
        matplotlib figure and axis
    """
    fig, ax = plt.subplots(figsize=figsize)

    cf = ax.contourf(
        X_mesh,
        Y_mesh,
        robust_mask.astype(int),
        levels=[-0.5, 0.5, 1.5],
    )

    cbar = plt.colorbar(cf, ax=ax, ticks=[0, 1])
    cbar.ax.set_yticklabels(['Not robust', 'Robust'])

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel(y_label, fontsize=11)
    ax.set_title(
        f'Robust region (lower ≥ {target_value:.0f} MPa)',
        fontsize=11
    )

    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))

    if show_grid:
        ax.set_axisbelow(False)
        ax.grid(
            True,
            color='black',
            linestyle=':',
            linewidth=0.65,
            which='major',
            alpha=0.5
        )

    plt.tight_layout()
    return fig, ax
