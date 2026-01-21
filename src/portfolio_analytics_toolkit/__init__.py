from .style import set_matplotlib_style, apply_axes_format
from .io import resolve_dataset_path, load_public_dataset
from .cv import build_oof_predictions
from .metrics import mae, p95_abs_error, metrics_from_oof, q_summary,iqr
from .uncertainty import compute_q
from .grids import make_design_grid
from .plots import plot_actual_vs_predicted,plot_residual_hist,plot_p95_abs_error,plot_p95_abs_error_hbar,plot_importance,plot_study_window_histogram,plot_mae_median_cv
from .importance import compute_permutation_importance, importance_by_fold

__all__ = [
    'set_matplotlib_style',
    'apply_axes_format',
    'resolve_dataset_path',
    'load_public_dataset',
    'build_oof_predictions',
    'mae',
    'p95_abs_error',
    'metrics_from_oof',
    'q_summary',
    'iqr',
    'compute_q',
    'plot_actual_vs_predicted',
    'plot_residual_hist',
    'plot_p95_abs_error',
    'plot_p95_abs_error_hbar',
    'plot_importance',
    'plot_study_window_histogram',
    'plot_mae_median_cv',
    'make_design_grid',
    'compute_permutation_importance',
    'importance_by_fold'
]

