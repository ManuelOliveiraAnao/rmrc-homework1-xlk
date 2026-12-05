# Homework II — Combined model: SMA20 gap + RSI(14)

This folder merges both technical indicators: Francisco's [SMA20 gap](../Francisco/README.md) (trend) and Manuel's [RSI(14)](../Manuel/README.md) (momentum oscillator). All four models use the identical target, lagged predictors, training-median earnings thresholds, 2,358 training sessions (30 Jan 2015 – 12 Jun 2024) and 595 holdout sessions (13 Jun 2024 – 27 Oct 2026).

## Model

$$
r_t=\alpha+\phi r_{t-1}+\beta r^{SP}_{t-1}+\eta v_{t-1}+\delta_G G_{t-1}+\delta_B B_{t-1}
+\theta\, g_{t-1}+\kappa\,(\mathrm{RSI}_{t-1}-50)+\varepsilon_t
$$

The model is estimated by OLS with HAC (5 lags) standard errors. The joint hypothesis $H_0:\theta=\kappa=0$ is tested with a HAC Wald test, and forecasts are compared with MSE, MAE, sign accuracy and Diebold-Mariano tests against the baseline.

## Estimation (training)

| Measure | Baseline | + SMA20 | + RSI14 | + SMA20 + RSI14 |
| --- | ---: | ---: | ---: | ---: |
| θ (SMA gap), HAC p | — | +0.0012 (0.954) | — | +0.0059 (0.856) |
| κ (RSI − 50), HAC p | — | — | −0.0003 (0.948) | −0.0015 (0.779) |
| R² | 0.03524 | 0.03525 | 0.03525 | 0.03529 |
| Adjusted R² | 0.03319 | 0.03279 | 0.03278 | 0.03242 |
| AIC | 8428.32 | 8430.31 | 8430.32 | 8432.21 |
| BIC | 8462.92 | 8470.67 | 8470.68 | 8478.33 |

- **Joint test:** θ = κ = 0 gives F = 0.044, **p = 0.957**. The two indicators together add nothing.
- **Collinearity:** the two indicators have a training correlation of **0.83** (VIFs 3.5 and 3.3, see [`vif_combined_model.csv`](results/vif_combined_model.csv)). Both are smoothed transformations of recent price changes, so they carry largely the same information. In the combined model both standard errors widen and both coefficients stay insignificant.
- AIC and BIC both rank the baseline first and the combined model last.

## Out-of-sample (holdout)

| Model | MSE (pp²) | MAE (pp) | Sign accuracy | MSE vs baseline | DM p-value |
| --- | ---: | ---: | ---: | ---: | ---: |
| Zero return | 2.8753 | 1.2214 | — | +0.44% | 0.75 |
| Training mean | 2.8674 | 1.2104 | 58.35% | +0.16% | 0.90 |
| Baseline | 2.8629 | 1.2128 | 56.32% | 0 | — |
| + SMA20 | 2.8632 | 1.2127 | 56.66% | +0.013% | 0.62 |
| + RSI14 | 2.8627 | 1.2128 | 55.99% | −0.004% | 0.77 |
| + SMA20 + RSI14 | 2.8639 | 1.2124 | 56.83% | +0.035% | 0.57 |

![Cumulative squared error vs baseline](figures/incremental_error_all.png)

None of the indicator models forecasts significantly better than the baseline, and the combined model has the highest MSE of the regressions. Because the models are nested, the DM test is conservative (a Clark-West test would be the formal alternative), but the MSE differences are so small that the conclusion would not change.

## Conclusion

Neither indicator, alone or combined, improves next-session XLK forecasts. The trend (SMA) and momentum (RSI) signals are strongly correlated, so combining them adds parameters without adding information. This penalises the information criteria and slightly worsens out-of-sample MSE.

The results support weak-form efficiency for XLK at the daily horizon. Simple price-based technical indicators do not beat a linear model with lagged market information, and even the constant training-mean forecast is hard to beat on MAE and sign accuracy.

Natural extensions:
- a GARCH variance equation, to forecast risk rather than the mean (where Homework I found strong predictability)
- longer forecast horizons
- regime-dependent effects, e.g. the RSI zones in high-VIX periods

## Reproduce

```bash
python Francisco/homework2.py
python Manuel/homework2.py
python Combined/combine.py
```
