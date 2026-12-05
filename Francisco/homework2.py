"""Evaluate whether the lagged XLK SMA gap improves next-session forecasts."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch


HERE = Path(__file__).resolve().parent
HW1 = HERE.parent / '01_without_aieu'
HOLDOUT = 595
WINDOW = 20
HAC_LAGS = 5
BASELINE = ['XLK_lag1', 'SP_lag1', 'VIX_change_lag1', 'GOOD_lag1', 'BAD_lag1']
EXTENDED = BASELINE + ['SMA_gap_lag1']


def load_sample():
    returns = pd.read_csv(HW1 / 'data/dataset.csv', index_col='Date', parse_dates=True)
    prices = pd.read_csv(HW1 / 'data/prices_raw.csv', index_col='Date', parse_dates=True)
    events = pd.read_csv(HW1 / 'results/original_sample/news_events.csv', parse_dates=['react'])
    for series in (returns, prices):
        if not series.index.is_unique or not series.index.is_monotonic_increasing:
            raise ValueError('Prices and returns must have unique dates in increasing order.')
    # The raw feed includes US equity holidays with a VIX quote but no XLK or S&P close.
    prices = prices.loc[~prices[['XLK', '^GSPC']].isna().all(axis=1)]
    if not np.isfinite(prices[['XLK', '^GSPC', '^VIX']]).all().all() or (prices <= 0).any().any():
        raise ValueError('Expected finite positive price and index levels.')
    changes = 100 * np.log(prices[['XLK', '^GSPC', '^VIX']]).diff()
    np.testing.assert_allclose(changes.loc[returns.index], returns[['r_XLK', 'r_SP', 'dVIX']], atol=1e-10)
    cutoff = returns.index[-HOLDOUT - 1]

    # Keep the corrected HW1 reaction dates. Use each label only on the following
    # session, so it is available by the preceding close even for pre-open releases.
    event_time = pd.to_datetime(events['datetime'], utc=True).dt.tz_convert('America/New_York')
    if not (event_time.dt.tz_localize(None).dt.normalize() <= events['react']).all():
        raise ValueError('An earnings timestamp is later than its reaction date.')
    same_day = event_time.dt.tz_localize(None).dt.normalize() == events['react']
    if (same_day & ((event_time.dt.hour * 60 + event_time.dt.minute) >= 9 * 60 + 30)).any():
        raise ValueError('A same-day event is not a pre-open release.')
    if not events['react'].isin(returns.index).all():
        raise ValueError('Expected a reaction date in the sample for each earnings event.')
    # A missing surprise cannot be classified as GOOD or BAD.
    events = events.loc[np.isfinite(events['Surprise(%)'])].copy()
    medians = events.loc[events['react'] <= cutoff].groupby('ticker')['Surprise(%)'].median()
    thresholds = events['ticker'].map(medians)
    if thresholds.isna().any():
        raise ValueError('All firms need a training-period median.')
    good = events['Surprise(%)'] > thresholds
    event_flags = pd.DataFrame({'GOOD': good.astype(int), 'BAD': (~good).astype(int)})
    event_flags = event_flags.groupby(events['react']).max().reindex(returns.index, fill_value=0)
    lagged = returns[['r_XLK', 'r_SP', 'dVIX']].join(event_flags).shift(1)
    lagged.columns = BASELINE

    indicator = pd.DataFrame({'XLK': prices['XLK']})
    indicator['SMA20'] = indicator['XLK'].rolling(WINDOW, min_periods=WINDOW).mean()
    indicator['SMA_gap'] = 100 * (indicator['XLK'] / indicator['SMA20'] - 1)
    # Shift on the price calendar before aligning to the target return date.
    lagged['SMA_gap_lag1'] = indicator['SMA_gap'].shift(1)
    sample = returns[['r_XLK']].join(lagged).dropna()
    if not sample.index.equals(returns.index[-len(sample):]):
        raise ValueError('Only the initial predictor warm-up may remove dates.')
    return sample, indicator, medians


def fit_and_forecast(train, test, predictors):
    x_train = sm.add_constant(train[predictors], has_constant='add')
    x_test = sm.add_constant(test[predictors], has_constant='add')
    fit = sm.OLS(train['r_XLK'], x_train).fit(cov_type='HAC', cov_kwds={'maxlags': HAC_LAGS}, use_t=True)
    return fit, fit.predict(x_test)


def make_plots(indicator, cutoff, forecasts):
    figure_dir = HERE / 'figures'
    figure_dir.mkdir(exist_ok=True)
    example = indicator.loc[cutoff - pd.Timedelta(days=365):cutoff]
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 5.7), sharex=True, layout='constrained')
    axes[0].plot(example['XLK'], color='#153249', label='XLK adjusted close')
    axes[0].plot(example['SMA20'], color='#c36c24', label='20-session SMA')
    axes[0].set(ylabel='Adjusted price (USD)', title='XLK price and its 20-session average during training')
    axes[0].legend(frameon=False)
    axes[1].plot(example['SMA_gap'], color='#167e92')
    axes[1].axhline(0, color='#56636e', linewidth=.8)
    axes[1].set(ylabel='Gap from SMA (%)', xlabel='Session date')
    fig.savefig(figure_dir / 'sma20_training.png', dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(9.4, 6), sharex=True, layout='constrained')
    axes[0].plot(forecasts['actual'], linewidth=.9, color='#63727f', label='Actual return')
    axes[0].plot(forecasts['sma20'], linewidth=1, color='#167e92', label='SMA model forecast')
    axes[0].set(ylabel='Log return (%)', title='One-session-ahead forecasts over the reserved period')
    axes[0].legend(frameon=False)
    for model, color, label in [('zero', '#929aa0', 'Zero return'), ('baseline', '#153249', 'Baseline'), ('sma20', '#167e92', 'Baseline + SMA')]:
        cumulative_loss = (forecasts['actual'] - forecasts[model]).pow(2).cumsum()
        axes[1].plot(cumulative_loss, color=color, label=label, linestyle='--' if model == 'baseline' else '-')
    axes[1].set(ylabel='Cumulative squared error (pp²)', xlabel='Target session')
    axes[1].legend(frameon=False)
    fig.savefig(figure_dir / 'holdout_forecasts.png', dpi=160)
    plt.close(fig)

    # A difference plot makes the SMA contribution visible when the two
    # accumulated forecast-error curves overlap at the original scale.
    extra_loss = ((forecasts['actual'] - forecasts['sma20']).pow(2)
                  - (forecasts['actual'] - forecasts['baseline']).pow(2)).cumsum()
    fig, ax = plt.subplots(figsize=(9.4, 3.8), layout='constrained')
    ax.plot(extra_loss, color='#167e92', linewidth=1.5)
    ax.axhline(0, color='#56636e', linewidth=.8)
    ax.set(title='Cumulative squared error added by the SMA20',
           ylabel='SMA model minus baseline (pp²)', xlabel='Target session')
    ax.grid(axis='y', alpha=.2)
    fig.savefig(figure_dir / 'sma20_incremental_error.png', dpi=160)
    plt.close(fig)


def main():
    output = HERE / 'results'
    output.mkdir(exist_ok=True)
    sample, indicator, medians = load_sample()
    train, test = sample.iloc[:-HOLDOUT], sample.iloc[-HOLDOUT:]
    forecasts = pd.DataFrame({'actual': test['r_XLK'], 'zero': 0.0, 'SMA_gap_lag1': test['SMA_gap_lag1']})
    forecasts['historical_mean'] = train['r_XLK'].mean()
    estimates, diagnostics = [], []
    for name, predictors in [('baseline', BASELINE), ('sma20', EXTENDED)]:
        fit, forecasts[name] = fit_and_forecast(train, test, predictors)
        ci = fit.conf_int()
        estimates.append(pd.DataFrame({
            'model': name, 'coefficient': fit.params, 'HAC_SE': fit.bse, 't': fit.tvalues,
            'p_value': fit.pvalues, 'CI95_low': ci[0], 'CI95_high': ci[1],
        }).rename_axis('term').reset_index())
        lb = acorr_ljungbox(fit.resid, lags=[10], return_df=True).iloc[0]
        fitted = fit.fittedvalues / fit.fittedvalues.std()
        reset_x = sm.add_constant(train[predictors], has_constant='add').assign(
            fitted_squared=fitted ** 2, fitted_cubed=fitted ** 3,
        )
        reset = sm.OLS(train['r_XLK'], reset_x).fit(cov_type='HAC', cov_kwds={'maxlags': HAC_LAGS})
        diagnostics.append({
            'model': name, 'n_train': int(fit.nobs), 'R2': fit.rsquared,
            'adjusted_R2': fit.rsquared_adj, 'AIC': fit.aic, 'BIC': fit.bic,
            'Ljung_Box_10_p': lb.lb_pvalue, 'ARCH_LM_5_p': het_arch(fit.resid, nlags=5)[1],
            'RESET_HAC_p': float(reset.f_test('fitted_squared = fitted_cubed = 0').pvalue),
        })

    metrics = []
    for model in ['zero', 'historical_mean', 'baseline', 'sma20']:
        errors = forecasts['actual'] - forecasts[model]
        nonzero = forecasts['actual'] != 0
        mse = errors.pow(2).mean()
        metrics.append({
            'model': model, 'n_test': len(test), 'MSE': mse, 'RMSE': np.sqrt(mse),
            'MAE': errors.abs().mean(),
            'direction_accuracy_pct': 100 * (np.sign(forecasts.loc[nonzero, 'actual']) ==
                                             np.sign(forecasts.loc[nonzero, model])).mean() if model != 'zero' else np.nan,
        })
    scores = pd.DataFrame(metrics).set_index('model')
    scores['MSE_change_vs_baseline_pct'] = 100 * (scores['MSE'] / scores.loc['baseline', 'MSE'] - 1)
    pd.concat(estimates, ignore_index=True).to_csv(output / 'coefficients.csv', index=False)
    pd.DataFrame(diagnostics).to_csv(output / 'training_diagnostics.csv', index=False)
    scores.to_csv(output / 'holdout_metrics.csv')
    forecasts.to_csv(output / 'holdout_forecasts.csv', index_label='Date')
    pd.DataFrame([{'split': label, 'start': data.index.min().date(), 'end': data.index.max().date(), 'n': len(data)}
                  for label, data in [('train', train), ('holdout', test)]]).to_csv(output / 'sample.csv', index=False)
    medians.to_csv(output / 'training_earnings_medians.csv', header=['median_surprise_pct'])
    train['SMA_gap_lag1'].describe().to_csv(output / 'indicator_descriptives.csv', header=['training_gap_pct'])
    make_plots(indicator, train.index.max(), forecasts)
    print(scores.to_string())


if __name__ == '__main__':
    main()
