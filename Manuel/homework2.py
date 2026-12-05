"""Evaluate whether the lagged XLK RSI(14) improves next-session forecasts.

Reuses Francisco/homework2.py for the sample, lag structure, earnings thresholds,
training/holdout split and OLS-HAC estimation, so both indicators are tested on
identical dates against the identical baseline.
"""

import importlib.util
import warnings
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


warnings.filterwarnings('ignore', category=FutureWarning)
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('francisco_hw2', HERE.parent / 'Francisco/homework2.py')
fr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fr)

RSI_WINDOW = 14
OVERBOUGHT, OVERSOLD = 70, 30


def rsi(close, window=RSI_WINDOW):
    """Wilder's RSI: 100 - 100 / (1 + average gain / average loss).

    Textbook seeding: the first averages are simple means of the first `window`
    changes; afterwards avg_t = (avg_{t-1} * (window - 1) + x_t) / window.
    """
    change = close.diff().to_numpy()
    gains, losses = np.clip(change, 0, None), np.clip(-change, 0, None)
    avg_gain = np.full(len(change), np.nan)
    avg_loss = np.full(len(change), np.nan)
    if len(change) > window:
        avg_gain[window] = gains[1:window + 1].mean()
        avg_loss[window] = losses[1:window + 1].mean()
        for t in range(window + 1, len(change)):
            avg_gain[t] = (avg_gain[t - 1] * (window - 1) + gains[t]) / window
            avg_loss[t] = (avg_loss[t - 1] * (window - 1) + losses[t]) / window
    return pd.Series(100 - 100 / (1 + avg_gain / avg_loss), index=close.index)


def load_sample():
    """Francisco's sample plus lagged RSI variables, on the same dates."""
    sample, indicator, medians = fr.load_sample()
    indicator['RSI14'] = rsi(indicator['XLK'])
    lagged = pd.DataFrame({
        # Centred at 50 so the coefficient reads as the effect of momentum strength.
        'RSI_lag1': indicator['RSI14'].shift(1) - 50,
        'OVERBOUGHT_lag1': (indicator['RSI14'] > OVERBOUGHT).astype(int).shift(1),
        'OVERSOLD_lag1': (indicator['RSI14'] < OVERSOLD).astype(int).shift(1),
    })
    sample = sample.join(lagged)
    if sample.isna().any().any():
        raise ValueError('RSI warm-up (15 closes) must fit inside the SMA20 warm-up.')
    return sample, indicator, medians


def split(sample):
    return sample.iloc[:-fr.HOLDOUT], sample.iloc[-fr.HOLDOUT:]


def diagnostics(name, fit, train, predictors):
    lb = acorr_ljungbox(fit.resid, lags=[10], return_df=True).iloc[0]
    fitted = fit.fittedvalues / fit.fittedvalues.std()
    reset_x = sm.add_constant(train[predictors], has_constant='add').assign(
        fitted_squared=fitted ** 2, fitted_cubed=fitted ** 3)
    reset = sm.OLS(train['r_XLK'], reset_x).fit(cov_type='HAC', cov_kwds={'maxlags': fr.HAC_LAGS})
    return {'model': name, 'n_train': int(fit.nobs), 'R2': fit.rsquared, 'adjusted_R2': fit.rsquared_adj,
            'AIC': fit.aic, 'BIC': fit.bic, 'Ljung_Box_10_p': lb.lb_pvalue,
            'ARCH_LM_5_p': het_arch(fit.resid, nlags=5)[1],
            'RESET_HAC_p': float(reset.f_test('fitted_squared = fitted_cubed = 0').pvalue)}


def coefficient_table(name, fit):
    ci = fit.conf_int()
    return pd.DataFrame({'model': name, 'coefficient': fit.params, 'HAC_SE': fit.bse, 't': fit.tvalues,
                         'p_value': fit.pvalues, 'CI95_low': ci[0], 'CI95_high': ci[1]}
                        ).rename_axis('term').reset_index()


def holdout_metrics(forecasts, models):
    """Same metrics as Francisco's script, plus Diebold-Mariano against the baseline."""
    rows = []
    nonzero = forecasts['actual'] != 0
    base_err = forecasts['actual'] - forecasts['baseline']
    for model in models:
        err = forecasts['actual'] - forecasts[model]
        mse = err.pow(2).mean()
        row = {'model': model, 'n_test': len(forecasts), 'MSE': mse, 'RMSE': np.sqrt(mse), 'MAE': err.abs().mean(),
               'direction_accuracy_pct': np.nan if model == 'zero' else 100 * (
                   np.sign(forecasts.loc[nonzero, 'actual']) == np.sign(forecasts.loc[nonzero, model])).mean()}
        if model != 'baseline':
            # DM test on squared-error differential; H0: equal predictive accuracy.
            d = err.pow(2) - base_err.pow(2)
            dm = sm.OLS(d.to_numpy(), np.ones(len(d))).fit(cov_type='HAC', cov_kwds={'maxlags': fr.HAC_LAGS})
            row.update(DM_stat_vs_baseline=float(dm.tvalues[0]),
                       DM_p_vs_baseline=float(2 * (1 - stats.norm.cdf(abs(dm.tvalues[0])))))
        rows.append(row)
    scores = pd.DataFrame(rows).set_index('model')
    scores['MSE_change_vs_baseline_pct'] = 100 * (scores['MSE'] / scores.loc['baseline', 'MSE'] - 1)
    return scores


def run_models(sample, specs):
    train, test = split(sample)
    forecasts = pd.DataFrame({'actual': test['r_XLK'], 'zero': 0.0})
    forecasts['historical_mean'] = train['r_XLK'].mean()
    estimates, diags, fits = [], [], {}
    for name, predictors in specs.items():
        fit, forecasts[name] = fr.fit_and_forecast(train, test, predictors)
        fits[name] = fit
        estimates.append(coefficient_table(name, fit))
        diags.append(diagnostics(name, fit, train, predictors))
    metrics = holdout_metrics(forecasts, ['zero', 'historical_mean'] + list(specs))
    return train, test, forecasts, pd.concat(estimates, ignore_index=True), pd.DataFrame(diags), metrics, fits


def make_plots(indicator, cutoff, forecasts):
    figure_dir = HERE / 'figures'
    figure_dir.mkdir(exist_ok=True)
    example = indicator.loc[cutoff - pd.Timedelta(days=365):cutoff]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.7), sharex=True, layout='constrained',
                             gridspec_kw={'height_ratios': [3, 2]})
    axes[0].plot(example['XLK'], color='#153249', label='XLK adjusted close')
    axes[0].set(ylabel='Adjusted price (USD)', title='XLK price and its 14-session RSI during training')
    axes[0].legend(frameon=False)
    axes[1].plot(example['RSI14'], color='#7a3f98')
    for level, color in [(OVERBOUGHT, '#c0392b'), (OVERSOLD, '#1e8449')]:
        axes[1].axhline(level, color=color, linewidth=.8, linestyle='--')
    axes[1].axhline(50, color='#56636e', linewidth=.6)
    axes[1].set(ylabel='RSI(14)', xlabel='Session date', ylim=(0, 100))
    fig.savefig(figure_dir / 'rsi14_training.png', dpi=160)
    plt.close(fig)

    extra_loss = ((forecasts['actual'] - forecasts['rsi14']).pow(2)
                  - (forecasts['actual'] - forecasts['baseline']).pow(2)).cumsum()
    fig, ax = plt.subplots(figsize=(9.4, 3.8), layout='constrained')
    ax.plot(extra_loss, color='#7a3f98', linewidth=1.5)
    ax.axhline(0, color='#56636e', linewidth=.8)
    ax.set(title='Cumulative squared error added by the RSI(14)',
           ylabel='RSI model minus baseline (pp²)', xlabel='Target session')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(figure_dir / 'rsi14_incremental_error.png', dpi=160)
    plt.close(fig)


def main():
    output = HERE / 'results'
    output.mkdir(exist_ok=True)
    sample, indicator, _ = load_sample()
    specs = {'baseline': fr.BASELINE,
             'rsi14': fr.BASELINE + ['RSI_lag1'],
             'rsi14_zones': fr.BASELINE + ['OVERBOUGHT_lag1', 'OVERSOLD_lag1']}
    train, test, forecasts, estimates, diags, metrics, _ = run_models(sample, specs)

    rsi_level = train['RSI_lag1'] + 50
    desc = rsi_level.describe()
    desc['share_overbought_pct'] = 100 * train['OVERBOUGHT_lag1'].mean()
    desc['share_oversold_pct'] = 100 * train['OVERSOLD_lag1'].mean()
    desc['corr_with_SMA_gap'] = train['RSI_lag1'].corr(train['SMA_gap_lag1'])
    desc['corr_with_XLK_lag1'] = train['RSI_lag1'].corr(train['XLK_lag1'])
    desc.to_csv(output / 'indicator_descriptives.csv', header=['training_RSI14'])
    # Average next-session return by RSI zone in the training sample.
    zone = np.select([rsi_level > OVERBOUGHT, rsi_level < OVERSOLD], ['overbought', 'oversold'], 'neutral')
    train.groupby(zone)['r_XLK'].agg(['count', 'mean', 'std']).to_csv(output / 'returns_by_rsi_zone.csv')

    estimates.to_csv(output / 'coefficients.csv', index=False)
    diags.to_csv(output / 'training_diagnostics.csv', index=False)
    metrics.to_csv(output / 'holdout_metrics.csv')
    forecasts.to_csv(output / 'holdout_forecasts.csv', index_label='Date')
    make_plots(indicator, train.index.max(), forecasts)
    print(estimates[estimates.term.str.contains('RSI|OVER')].to_string(index=False))
    print(diags.to_string(index=False))
    print(metrics.to_string())
    print(desc.to_string())


if __name__ == '__main__':
    main()
