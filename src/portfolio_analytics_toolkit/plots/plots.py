from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


'''
plot actual vs predicted
'''

def make_actual_vs_predicted(df,models_dict):
    oof_df = df.copy()
    models = models_dict.keys()
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6*n,5), sharex=True)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df.model_id.isin(models)]

        ax.scatter(g['y_true'], g['y_pred'], alpha=0.6)
        lo, hi = g['y_true'].min(), g['y_true'].max()

        ax.plot([lo, hi], [lo, hi])
        ax.set_title(f'Actual vs Predicted (OOF) — {model}')
        ax.set_xlabel('Actual UTS (MPa)')
        ax.set_ylabel('Predicted UTS (MPa)')

    plt.tight_layout()
    plt.show()



'''
residual histograms comparison
'''

def make_residual_hist_plot(df,models_dict):
    
    oof_df = df.copy()
    models = models_dict.keys()
    n = len(models_dict)

    fig, axes = plt.subplots(1, n, figsize=(6*n,5), sharex=True)

    for ax, model in zip(axes, models):
        g = oof_df[oof_df.model_id.isin(models)]
        
        ax.hist(g['residual'], bins=30)
        ax.set_title(f'Residual distribution - {model}')
        ax.set_xlabel('Residual (MPa)')
        ax.set_ylabel('Count')
        ax.xaxis.set_major_locator(MultipleLocator(10))
        ax.xaxis.set_minor_locator(MultipleLocator(5))
        ax.grid(which='minor', linestyle='--')


    plt.tight_layout()
    plt.show()


'''
p95 abs error bar plot
'''

def make_p95_abs_error_plot(df):

    plt.figure(figsize=(7,4.5))

    plt.bar(df.model_id,df.p95_abs_error)
    plt.title('p95 absolute error across models')
    plt.xlabel('Model')
    plt.ylabel('Absolute error')

    plt.tight_layout()
    plt.show()

def make_p95_abs_error_h_bar_plot(df):

    plt.figure(figsize=(7,4.5))

    model_ordered = df.sort_values(by='p95_abs_error',ascending=False).copy().round(1)

    plt.barh(model_ordered.model_id,model_ordered.p95_abs_error, align='center',color='#1F4E79',alpha=0.65)
    plt.title('p95 OOF - Absolute error across models',fontsize=11)
    for model,value in zip(model_ordered.model_id.values,model_ordered.p95_abs_error.values):
        plt.text(value - 1.7 ,model,str(value) + ' Mpa',alpha=0.95,color='white',fontsize=15)
    plt.xticks([])
    # plt.xlabel('Absolute error [MPa]')
    plt.ylabel('Model')
    # plt.savefig('/home/wenzel/Documents/data_projects/sc02-chemistry-only-mechanical-properties/assets/' + 'sc02_p95_absolute_error'+'.png',dpi=120,bbox_inches='tight')
    plt.tight_layout()
    plt.show()
    
'''
permutation importance plot
'''
def make_importance_plot(df):
    imp_df = df.copy()
    models = imp_df.model_id.unique()
    n = len(models)

    fig, axes = plt.subplots(1, n, figsize=(6*n,5.5), sharey=True)
    for ax, model in zip(axes, models):
        g = imp_df[imp_df['model_id'] == model].sort_values('importance_mean')
        ax.barh(
            g['feature'],
            g['importance_mean'],
            xerr=g['importance_std'],
            capsize=4
        )
        ax.set_title(model)

    fig.supxlabel('Permutation importance')
    axes[0].set_ylabel('Feature')
    fig.suptitle('Permutation importance by model')
    plt.tight_layout()
    plt.show()


def study_window_histogram(df,target_col):

    plt.figure(figsize=(7,4.5))
    
    plt.hist(df[target_col], bins=30)
    plt.xlabel(target_col)
    plt.ylabel('count')
    plt.title('UTS distribution (study window)')
    plt.show()

'''
mae median bar plot by fold
'''

def mae_median_cv_plot(df):

    fold_summary_df = df
    n = len(fold_summary_df.index.unique().to_list())
    fig, ax = plt.subplots(figsize=(n*2.3, n*1.7))

    bar_colors = ['slategray', 'slategray', 'indianred']

    ax.bar(
        fold_summary_df.index,
        fold_summary_df['mae_median'],
        yerr=fold_summary_df['mae_iqr'] / 2,
        capsize=5,
        color=bar_colors
    )

    ax.set_ylabel('MAE (MPa)')
    ax.set_title('Cross-validated MAE (median) with robustness (IQR)',fontsize=11)
    ax.axhline(0, color='black', linewidth=0.8)

    plt.show()