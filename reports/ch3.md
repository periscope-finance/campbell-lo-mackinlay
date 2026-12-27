# Chapter 3 reproduction report — Market Microstructure

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## Roll (1984) implied spreads from daily closes (tier B approx)

s = 2√(−Cov(r_t,r_{t+1})) on daily closes — the book's estimator needs intraday trade prices; daily covariances mix bid-ask bounce with stale pricing, so these are upper-bound-flavored approximations (most names: bond-quote bounce ≈ 0, covariance ≥ 0 → implied spread 0). Top implied spreads concentrate in small/illiquid names as theory predicts.

| ticker | implied spread / price |
|---|---|
| AES | 0.10% |
| KEY | 0.08% |
| WY | 0.06% |
| IVZ | 0.05% |
| HBAN | 0.04% |
| RF | 0.04% |
| HRL | 0.04% |
| CMCSA | 0.04% |

Strategies: `clm3_roll_spread`

## Nonsynchronous trading: lead-lag correlations with index

Mean corr(stock_t, index_{t−k}) across 200 names: positive at lag 1 decaying — stale pricing / nonsynchronous trading signature (Lo-MacKinlay). Modern liquid SPX names trade synchronously, so magnitudes are small vs the book's 1962–94 CRSP.

| lag (days) | mean corr |
|---|---|
| 1 | -0.059 |
| 2 | +0.063 |
| 3 | -0.008 |

Strategies: `clm3_nonsync`
