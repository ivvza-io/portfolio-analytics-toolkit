from __future__ import annotations

from matplotlib.ticker import FormatStrFormatter
import matplotlib.pyplot as plt


def set_matplotlib_style(style_name: str = 'ggplot') -> None:
    '''
    Set a consistent matplotlib style for all figures.
    '''
    plt.style.use(style_name)


def apply_axes_format(
    ax,
    x_fmt: str = '%.2f',
    y_fmt: str = '%.2f',
    grid: bool = True,
    grid_linestyle: str = ':',
    grid_linewidth: float = 0.8,
) -> None:
    '''
    Apply consistent tick formatting and grid behavior to an Axes.
    '''
    ax.xaxis.set_major_formatter(FormatStrFormatter(x_fmt))
    ax.yaxis.set_major_formatter(FormatStrFormatter(y_fmt))
    if grid:
        ax.grid(True, linestyle=grid_linestyle, linewidth=grid_linewidth)
