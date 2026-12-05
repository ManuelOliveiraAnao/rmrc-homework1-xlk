# Homework II  Francisco  XLK forecasts with a 20 session moving average

## 1 Research question and data

Does the gap between XLK's adjusted close and its 20-session simple moving average improve forecasts of the next session's XLK return, after accounting for lagged information from Homework I?

The new data series is the **SMA gap**, derived from the XLK adjusted closes already in the repository. The forecast design also changes the timing of the existing predictors. Each forecast uses information through the previous session's close. GOOD and BAD are recalculated using medians from the training period, so the reserved period cannot determine the classification thresholds.

The training gap has a mean of **0.74%**, standard deviation of **3.08 percentage points**, median of **1.15%**, and range of **−19.57% to 11.99%**. The first 19 return observations are unavailable for the comparison because the first forecast needs 20 previous closes. See [training statistics](results/indicator_descriptives.csv) and the [price and indicator figure](figures/sma20_training.png).

## 2 Technical indicator

The simple moving average (SMA) gives each of the most recent 20 trading sessions equal weight. It smooths prices and is commonly used to judge trend direction or identify price crossings. Twenty sessions are about one trading month. This draft uses that window throughout. See [Fidelity's Simple Moving Average guide](https://www.fidelity.com/learning-center/trading-investing/technical-analysis/technical-indicator-guide/sma).

$$
\mathrm{SMA}_{20,t-1}=\frac{1}{20}\sum_{j=1}^{20}P_{t-j},
\qquad
g_{t-1}=100\left(\frac{P_{t-1}}{\mathrm{SMA}_{20,t-1}}-1\right).
$$

A value of `+3` means that XLK closed 3% above its recent average. A positive coefficient on the gap is consistent with continuation and a negative one is consistent with reversal, after accounting for the other predictors. The gap expresses the signal on a comparable scale across different XLK price levels.

## 3 Model and inference

Let $r_t$ be the XLK close-to-close log return multiplied by 100. The extended conditional mean is

$$
r_t=\alpha+\phi r_{t-1}+\beta r^{SP}_{t-1}+\eta v_{t-1}
+\delta_G G_{t-1}+\delta_B B_{t-1}+\theta g_{t-1}+\varepsilon_t.
$$

Here $v_s=100[\log(\mathrm{VIX}_s)-\log(\mathrm{VIX}_{s-1})]$. The baseline uses the same predictors and dates with $\theta=0$. The lag of XLK return controls for short-run dynamics. Both models use OLS with HAC standard errors at five lags. We test $H_0:\theta=0$ at 5%, report its 95% confidence interval, and compare training fit and forecast errors. Residual Ljung–Box, ARCH-LM and HAC RESET tests check serial dependence, conditional heteroskedasticity and specification, respectively. The primary holdout metric is MSE, with MAE and sign accuracy as secondary measures. Two simple benchmarks forecast a constant return of zero or the average return in the training sample.

The S&P 500 return, VIX change and corrected Homework I earnings reaction dates are lagged by one trading session. A release must have occurred by its reaction session's close for it to be used in the next forecast. GOOD indicates a surprise strictly above the firm's training median, while BAD indicates a surprise at or below it. The single event with a missing surprise has neither flag. If firms report on the same reaction date, the two flags can both be active. The archive is a historical snapshot, so this is a retrospective experiment using chronological information, without a separate audit of point-in-time revisions.

## 4 Estimation results

Both regressions use **2,358 training sessions**, ending on **12 June 2024**. See the [complete coefficient table](results/coefficients.csv) and [training diagnostics](results/training_diagnostics.csv).

| Measure | Baseline | Baseline + SMA gap |
| --- | ---: | ---: |
| Training R² | 0.035243 | 0.035248 |
| Adjusted R² | 0.033192 | 0.032786 |
| AIC | 8428.32 | 8430.31 |
| BIC | 8462.92 | 8470.67 |

The SMA coefficient is **+0.00121 percentage points of next-session return** for each percentage point of distance above the moving average, holding the other predictors fixed. The HAC **p-value is 0.954**, with a 95% confidence interval of **[−0.0398, +0.0422]**. We do not reject $\theta=0$. AIC and BIC both favor the baseline. Both models reject the Ljung–Box, ARCH-LM and RESET nulls at 5%, so the simple conditional-mean specification leaves structure in the errors.

## 5 Out of sample forecasts

The last **595 sessions**, from **13 June 2024 to 27 October 2026**, are reserved. Coefficients and earnings thresholds stay fixed after training. Each prediction is one session ahead and uses the latest available values from the previous close, including realized history from earlier holdout sessions. The experiment therefore simulates a sequence of daily forecasts. Compare the [daily forecasts](results/holdout_forecasts.csv), [metrics](results/holdout_metrics.csv) and [forecast figure](figures/holdout_forecasts.png).

| Model | MSE (pp²) | MAE (pp) | Sign accuracy |
| --- | ---: | ---: | ---: |
| Zero return | 2.875338 | 1.221360 | Not applicable |
| Training mean | 2.867366 | 1.210358 | 58.35% |
| Baseline | 2.862867 | 1.212777 | 56.32% |
| Baseline + SMA gap | 2.863226 | 1.212722 | 56.66% |

Adding the SMA raises MSE by **0.013%** relative to the baseline. The [incremental error figure](figures/sma20_incremental_error.png) subtracts each baseline squared error from the corresponding SMA squared error and accumulates the differences. It ends at **+0.214 pp²**, showing how small the overall change is. MAE falls by just **0.00006 percentage points** and sign accuracy increases by **0.34 percentage points**. These differences are descriptive. Sign accuracy excludes zero realized returns. The training-mean benchmark predicts a positive return every day and still beats both regressions on sign accuracy and MAE. Both regressions achieve slightly lower MSE than the training mean.

## 6 Conclusion

The 20-session SMA gap shows little incremental predictive value for XLK in this specification and sample. The test coefficient is near zero, both information criteria favor the baseline, and the holdout error is nearly identical. The indicator is easy to calculate and explain, but averaging introduces lag and can duplicate information already present in recent returns. The lagged OLS approach is transparent and provides a fair test of the added predictor. A dynamic conditional mean could address remaining serial dependence, while a GARCH variance equation could address time-varying forecast uncertainty. Evaluating either extension would require a comparable holdout design.

## Reproduce and combine

From the repository root, install `requirements.txt` and run `python Francisco/homework2.py`. The script reads the cached Homework I price, return and corrected earnings files. It writes results and figures under this folder. See [Homework I source update](HOMEWORK_I_UPDATE.md) for the figures superseded by the corrected repository snapshot.

When comparing with Manuel's version, align the target, information cutoff and holdout dates first. Then compare each indicator with the same baseline before testing any combined model.
