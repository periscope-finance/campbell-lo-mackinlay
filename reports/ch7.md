# Chapter 7 reproduction report — Present-Value Relations

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## Present-value proxy: returns on price-trend gap (tier B, no dividends)

Campbell-Shiller needs dividends (estate panel has none; sec_fsds dividend aggregates are annual/firm-level — flagged B). Price-only version: 3y-ahead log return on HP-trend gap of log price: slope -1.11, HAC t -9.02, R² 0.137. Var(log p)/Var(trend) = 1.01 > 1 — Shiller-style excess volatility flavor: prices move more than the smoothed fundamental proxy. Sign/magnitude only; not the book's dividend-based decomposition.

| quantity | value |
|---|---|
| slope (3y ret on gap) | -1.11 |
| HAC t | -9.02 |
| R² | 0.137 |
| Var(log p)/Var(trend) | 1.01 |

Strategies: `clm7_present_value`
