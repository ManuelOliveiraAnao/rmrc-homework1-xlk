# Homework II — Manuel — XLK forecasts with the 14-session RSI

## 1 Research question and data

Does XLK's 14-session Relative Strength Index (RSI) improve forecasts of the next session's XLK return, after accounting for the lagged Homework I information?

The new data series is the **RSI(14)**, computed from the XLK adjusted closes already in the repository. Everything else (target, lag structure, training-median GOOD/BAD thresholds, sample and holdout) is taken directly from [Francisco's script](../Francisco/homework2.py), so both indicators are tested on identical dates against the identical baseline.

Training statistics (2,358 sessions, see [descriptives](results/indicator_descriptives.csv) and [figure](figures/rsi14_training.png)):

| Statistic | RSI(14) |
| --- | ---: |
| Mean | 56.1 |
| Standard deviation | 11.4 |
| Median | 57.1 |
| Range | 20.6 to 84.5 |
| Sessions overbought (RSI > 70) | 11.5% |
| Sessions oversold (RSI < 30) | 1.0% |
| Correlation with the SMA20 gap | 0.83 |
| Correlation with the previous XLK return | 0.30 |

The mean above 50 reflects XLK's strong uptrend in 2015–2024: gains dominated losses, so the indicator spent far more time overbought than oversold.

Average next-session XLK return by RSI zone in training ([table](results/returns_by_rsi_zone.csv)):

| Zone | Sessions | Mean return (%) | St. dev. (%) |
| --- | ---: | ---: | ---: |
| Oversold (< 30) | 24 | +1.05 | 2.57 |
| Neutral | 2,064 | +0.08 | 1.51 |
| Overbought (> 70) | 270 | −0.01 | 0.90 |

The pattern is the textbook mean-reversion one (bounces after oversold readings), but only 24 oversold sessions support it, and their returns are very dispersed.

## 2 Technical indicator

The RSI (Wilder, 1978, *New Concepts in Technical Trading Systems*) is a **momentum oscillator** bounded between 0 and 100. It compares the size of recent gains with recent losses:

$$
\mathrm{RSI}_t = 100 - \frac{100}{1+RS_t},\qquad RS_t=\frac{\overline{U}_t}{\overline{D}_t},
$$

where $\overline{U}_t$ and $\overline{D}_t$ are Wilder-smoothed averages of daily up-moves and down-moves over 14 sessions: the first value is the simple mean of the first 14 moves, then $\overline{U}_t=(13\,\overline{U}_{t-1}+U_t)/14$ (and likewise for $\overline{D}_t$).

**Usual role:**
- Readings **above 70** are read as *overbought*: the price has risen fast and may pull back.
- Readings **below 30** are read as *oversold*: the price may rebound.
- So the RSI is mainly used as a **mean-reversion / reversal** signal, and secondarily to confirm trend strength (persistently above 50 in uptrends).

It complements Francisco's SMA20 gap, a **trend** indicator, although both are built from recent price changes and turn out to be highly correlated (0.83).

Source: [Fidelity, Relative Strength Index (RSI) guide](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/RSI); Wilder (1978).

## 3 Model and inference

Same notation as Francisco's README. The extended conditional mean is

$$
r_t=\alpha+\phi r_{t-1}+\beta r^{SP}_{t-1}+\eta v_{t-1}
+\delta_G G_{t-1}+\delta_B B_{t-1}+\kappa\,(\mathrm{RSI}_{t-1}-50)+\varepsilon_t .
$$

Centring at 50 makes $\kappa$ the change in expected return per RSI point away from neutral. Under the usual reversal reading, $\kappa < 0$.

A robustness version replaces the continuous RSI with the two classic zone dummies, $\mathbb{1}[\mathrm{RSI}_{t-1}>70]$ and $\mathbb{1}[\mathrm{RSI}_{t-1}<30]$.

- **Estimation:** OLS with HAC (Newey-West, 5 lags) standard errors.
- **Inference:** $H_0:\kappa=0$ at 5%, with a 95% confidence interval.
- **Fit and specification:** R², adjusted R², AIC and BIC; residual Ljung-Box, ARCH-LM and HAC RESET.
- **Forecast evaluation:** MSE (primary), MAE and sign accuracy. In addition to Francisco's metrics, a **Diebold-Mariano (DM) test** checks whether the difference in squared forecast errors against the baseline is statistically significant (H₀: equal predictive accuracy, HAC variance).

## 4 Estimation results

Training: 2,358 sessions, 30 January 2015 – 12 June 2024 ([coefficients](results/coefficients.csv), [diagnostics](results/training_diagnostics.csv)).

| Measure | Baseline | + RSI(14) | + RSI zones |
| --- | ---: | ---: | ---: |
| RSI coefficient (HAC p) | — | −0.00025 (0.949) | — |
| Overbought dummy (HAC p) | — | — | −0.026 (0.695) |
| Oversold dummy (HAC p) | — | — | +0.669 (0.077) |
| Training R² | 0.03524 | 0.03525 | 0.03731 |
| Adjusted R² | 0.03319 | 0.03278 | 0.03444 |
| AIC | 8428.32 | 8430.32 | 8427.26 |
| BIC | 8462.92 | 8470.68 | 8473.39 |

- **Continuous RSI:** κ has the expected negative (reversal) sign but is essentially zero. Its 95% CI is [−0.0078, +0.0073], so we do not reject κ = 0, and AIC and BIC both favour the baseline.
- **Zone dummies:** the oversold dummy is large (+0.67 pp next-day return) and borderline significant at 10% but not 5%. AIC slightly prefers this version (−1.06) while BIC rejects it (+10.5). The effect rests on 24 sessions, so it is fragile.
- **Diagnostics:** as in Francisco's models, all versions reject the Ljung-Box, ARCH-LM and RESET nulls. A linear OLS mean leaves serial dependence and strong conditional heteroskedasticity in the errors.

## 5 Out-of-sample forecasts

Holdout: the last **595 sessions** (13 June 2024 – 27 October 2026), one session ahead, with coefficients fixed after training ([metrics](results/holdout_metrics.csv), [forecasts](results/holdout_forecasts.csv), [incremental error figure](figures/rsi14_incremental_error.png)).

| Model | MSE (pp²) | MAE (pp) | Sign accuracy | MSE vs baseline | DM p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero return | 2.8753 | 1.2214 | — | +0.44% | 0.75 |
| Training mean | 2.8674 | 1.2104 | 58.35% | +0.16% | 0.90 |
| Baseline | 2.8629 | 1.2128 | 56.32% | 0 | — |
| + RSI(14) | 2.8627 | 1.2128 | 55.99% | −0.004% | 0.77 |
| + RSI zones | 2.8548 | 1.2151 | 55.14% | −0.28% | 0.71 |

- The continuous RSI lowers MSE by a negligible 0.004%.
- The zone version lowers MSE by 0.28%, the best of all models, but its MAE and sign accuracy are *worse*.
- **No difference is statistically significant** (all DM p-values > 0.7). The naive training-mean forecast still has the best MAE and sign accuracy.

## 6 Conclusion

The RSI(14) does not provide reliable incremental predictive power for next-day XLK returns. The continuous signal is flat. The classic "buy oversold" reading points the right way, both in training and in a slightly lower holdout MSE, but it rests on very few events and is not significant in or out of sample.

This is consistent with weak-form market efficiency for a liquid, heavily traded ETF: a widely known price-based signal is unlikely to remain profitable.

- **Advantages:** simple, bounded and easy to interpret, with a clear economic story (overreaction and reversal).
- **Disadvantages:**
  - It is a deterministic function of past prices, so it largely duplicates information in lagged returns and in other price-based indicators (correlation 0.83 with the SMA gap).
  - The 70/30 thresholds are conventions, not estimated.
  - Daily returns are dominated by noise: R² is only about 3.5% even in training.

The combined test with Francisco's SMA20 is in [`../Combined/`](../Combined/README.md).

## Reproduce

From the repository root: `python Manuel/homework2.py`. It imports Francisco's sample construction, so both scripts always share dates and thresholds.
