from .style import set_matplotlib_style, apply_axes_format
from .io import resolve_dataset_path, load_public_dataset
from .cv import build_oof_predictions
from .metrics import mae, p95_abs_error, metrics_from_oof, q_summary,iqr
from .uncertainty import compute_q
from .grids import make_design_grid
from .plots import make_actual_vs_predicted, make_residual_hist_plot, make_p95_abs_error_plot,make_p95_abs_error_h_bar_plot,make_importance_plot, study_window_histogram, mae_median_cv_plot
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
    'make_design_grid',
    'make_actual_vs_predicted',
    'make_residual_hist_plot',
    'make_p95_abs_error_plot',
    'mae_median_cv_plot',
    'study_window_histogram',
    'compute_permutation_importance',
    'importance_by_fold',
    'make_importance_plot',
    'make_p95_abs_error_h_bar_plot'
]
