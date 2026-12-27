# Chapter 2 reproduction report — The Predictability of Asset Returns

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## Variance ratios of EW index log returns (2018–2026)

Lo-MacKinlay overlapping VR(q): VR<1 at all horizons (mean reversion / nonsynchronous pricing at daily frequency); only q=2 rejects the homoskedastic random walk (z*≈−4.8) — heteroskedasticity-robust z̃ would shrink this. Book's CRSP portfolios show VR>1 at longer horizons on weekly/monthly data; daily EW 2018–2026 is a different regime (post-decimalization, ETF arbitrage).

| q (days) | VR(q) | z* (homosk.) |
|---|---|---|
| 2 | 0.898 | -4.83 |
| 5 | 0.928 | -1.57 |
| 10 | 0.904 | -1.34 |
| 20 | 0.907 | -0.89 |

Strategies: `clm2_variance_ratio`

## Long-horizon predictability regressions (Newey-West)

252d return on term spread (10y−3m): slope -0.036, HAC t -1.55, R² 0.069. 21d return on trailing 21d return: slope -0.174, t -2.34. Overlapping observations inflate naive t-stats — HAC with horizon lags is the book's correction, applied here.

| regression | slope | HAC t | R² |
|---|---|---|---|
| 252d ret ~ term spread | -0.036 | -1.55 | 0.069 |
| 21d ret ~ trailing 21d ret | -0.174 | -2.34 | 0.030 |

Strategies: `clm2_long_horizon`

## Normality diagnostics (Problem 2.5.5 style)

Daily EW returns: skew -0.82, excess kurtosis 17.6, Jarque-Bera p≈0.0e+00, studentized range 20.0. Normality overwhelmingly rejected (fat tails) — motivating the heteroskedasticity-robust statistics used throughout the book.

| statistic | value |
|---|---|
| skew | -0.82 |
| excess kurtosis | 17.6 |
| Jarque-Bera p | 0.0e+00 |
| studentized range | 20.0 |

Strategies: `clm2_normality`
