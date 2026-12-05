"""Combine both technical indicators: baseline, +SMA20, +RSI14 and +both on identical dates."""

import importlib.util
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm

warnings.filterwarnings('ignore', category=FutureWarning)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('manuel_hw2', HERE.parent / 'Manuel/homework2.py')
mn = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mn)
fr = mn.fr

SPECS = {
    'baseline': fr.BASELINE,
    'sma20': fr.BASELINE + ['SMA_gap_lag1'],
    'rsi14': fr.BASELINE + ['RSI_lag1'],
    'sma20_rsi14': fr.BASELINE + ['SMA_gap_lag1', 'RSI_lag1'],
}
COLORS = {'sma20': '#167e92', 'rsi14': '#7a3f98', 'sma20_rsi14': '#c36c24'}


def main():
    output = HERE / 'results'
    output.mkdir(exist_ok=True)
    sample, _, _ = mn.load_sample()
    train, test, forecasts, estimates, diags, metrics, fits = mn.run_models(sample, SPECS)

    both = fits['sma20_rsi14']
    joint = both.wald_test('SMA_gap_lag1 = 0, RSI_lag1 = 0', scalar=True)
    X = sm.add_constant(train[SPECS['sma20_rsi14']])
    vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(1, X.shape[1])],
                    index=X.columns[1:], name='VIF')
    tests = pd.DataFrame([
        {'test': 'Joint H0: theta_SMA = theta_RSI = 0 (HAC Wald, F form)', 'statistic': float(joint.statistic),
         'p_value': float(joint.pvalue)},
        {'test': 'Training correlation SMA gap vs RSI', 'statistic': train['SMA_gap_lag1'].corr(train['RSI_lag1']),
         'p_value': float('nan')},
    ])

    estimates.to_csv(output / 'coefficients.csv', index=False)
    diags.to_csv(output / 'training_diagnostics.csv', index=False)
    metrics.to_csv(output / 'holdout_metrics.csv')
    forecasts.to_csv(output / 'holdout_forecasts.csv', index_label='Date')
    tests.to_csv(output / 'indicator_tests.csv', index=False)
    vif.to_csv(output / 'vif_combined_model.csv')

    figure_dir = HERE / 'figures'
    figure_dir.mkdir(exist_ok=True)
    base_sq = (forecasts['actual'] - forecasts['baseline']).pow(2)
    fig, ax = plt.subplots(figsize=(9.4, 4.2), layout='constrained')
    for model, label in [('sma20', 'Baseline + SMA20'), ('rsi14', 'Baseline + RSI14'),
                         ('sma20_rsi14', 'Baseline + SMA20 + RSI14')]:
        ax.plot(((forecasts['actual'] - forecasts[model]).pow(2) - base_sq).cumsum(),
                color=COLORS[model], linewidth=1.4, label=label)
    ax.axhline(0, color='#56636e', linewidth=.8)
    ax.set(title='Cumulative squared error relative to the baseline (below 0 = better than baseline)',
           ylabel='Model minus baseline (pp²)', xlabel='Target session')
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.2)
    fig.savefig(figure_dir / 'incremental_error_all.png', dpi=160)
    plt.close(fig)

    print(estimates[estimates.term.isin(['SMA_gap_lag1', 'RSI_lag1'])].to_string(index=False))
    print(diags.to_string(index=False))
    print(metrics.to_string())
    print(tests.to_string(index=False))
    print(vif.round(2).to_string())


if __name__ == '__main__':
    main()
