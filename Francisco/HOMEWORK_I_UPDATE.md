# Homework I results after the earnings correction

The reference for Homework II is [commit 66e58e5](https://github.com/ManuelOliveiraAnao/rmrc-homework1-xlk/commit/66e58e5d130dcc10e94b8220aee79097e7694d95). The updated pipeline excludes earnings releases from before the sample. It uses 141 releases on 139 trading dates, with 68 GOOD dates and 71 BAD dates. Both the original models and the AI-EU extensions were rerun. Use the values below when consulting older November presentation or quiz notes.

| Result | Current value |
| --- | ---: |
| OLS estimate for market beta, M3 | 1.218 (approximately) |
| OLS M3 R² | 84.53% |
| OLS HAC RESET p-value, through cubic terms | 0.0080 |
| OLS residual Ljung–Box p-value, 10 lags | 0.0575 |
| OLS residual excess kurtosis | 2.712 |
| OLS residual ARCH-LM statistic, 5 lags | 329.73 |
| Final Gaussian GJR-GARCH-M market beta | 1.2547 |
| Final model GOOD coefficient | +0.3357 pp |
| Final model GOOD p-value | 0.0000473 |
| Final model BAD coefficient | +0.0138 pp |
| Final model BAD p-value | 0.8739 |
| Final model asymmetry p-value | 0.5662 |
| Final model in-mean term p-value | 0.4810 |
| Final model persistence and half-life | 0.9812 and 36.5 sessions |
| Unit persistence p-value | 0.1452 |
| Ljung–Box p-value on standardized residuals, 10 lags | 0.5168 |
| Ljung–Box p-value on squared standardized residuals, 5 lags | 0.0375 |
| ARCH-LM p-value on standardized residuals, 5 lags | 0.0302 |
| Standardized residual excess kurtosis | 2.016 |
| AI-EU coefficient p-value, mean-only extension | 0.3895 |
| AI-EU variance-only change in AIC and BIC | −1.25 and +4.75 |
| AI-EU mean-only change in holdout MSE | −0.032% |

The main conclusions still hold. The results show strong market exposure and a positive association with GOOD earnings, persistent volatility with remaining ARCH effects, and little evidence of a useful gain from AI-EU. The corrected OLS residual Ljung–Box at 10 lags now fails to reject at 5%, while the RESET and ARCH diagnostics still reject. BIC favors the baseline across the AI-EU extensions.

Sources: [original results](../01_without_aieu/results/original_sample/summary.txt), [model comparison methodology](../03_comparison/METHODOLOGY.md), and [holdout comparison](../03_comparison/results/holdout_comparison.csv). Homework II differs in its forecast timing, model and earnings thresholds, so its metrics should be compared within Homework II.
