# The Econometrics of Financial Markets (Campbell, Lo, MacKinlay 1997) — tier map

12 chapters + appendix. Estate substitutes flagged (FRED rates via fredgraph
CSV; book data: CRSP 1962–1994, NYSE/AMEX trades tape). statsmodels is the
primary econometrics library throughout (proper lib, no hand-rolled estimators
beyond closed-form test statistics the book prints).

| id | chapter | item | tier |
|---|---|---|---|
| clm1_intro | 1 | Joint-hypothesis framing | T |
| clm2_variance_ratio | 2 | Lo-MacKinlay variance ratio test (overlapping) | A |
| clm2_long_horizon | 2 | Long-horizon predictability regressions (HAC) | A |
| clm2_normality | 2 | Skew/kurtosis/studentized range of returns | A |
| clm3_roll_spread | 3 | Roll (1984) implied bid-ask spread | B |
| clm3_nonsync | 3 | Nonsynchronous-trading lead-lag correlations | A |
| clm4_event_study | 4 | Market-model CAR around earnings (standardized) | A |
| clm5_capm | 5 | CAPM time-series regressions + GRS test | A |
| clm5_beta_stability | 5 | Beta stability across subsamples | A |
| clm6_multifactor | 6 | Observable-factor regressions + GRS (APT/ICAPM factors) | A |
| clm7_present_value | 7 | Campbell-Shiller log-linear variance decomposition | B |
| clm8_icapm | 8 | Two-pass multifactor (macro factors) pricing | B |
| clm9_bs_hedge | 9 | Black-Scholes + Monte Carlo delta-hedge error (Prob. 9.4) | A |
| clm10_expectations | 10 | Expectations theory: forward-spot regressions | A |
| clm11_vasicek_fit | 11 | Vasicek/affine fit to short rate + curve RMSE | A |
| clm12_markov | 12 | Hamilton Markov-switching regimes | A |
| clm12_nn_kernel | 12 | NN forecast (Prob. 12.2) + kernel beta (Prob. 12.3) | A |
| clm12_asymmetry | 12 | Return-volatility asymmetry (EGARCH vs GARCH) | A |
| clmA_appendix | App | Math/statistics appendix inventory | T |
