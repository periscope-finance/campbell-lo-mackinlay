# Chapter 9 reproduction report — Derivative Pricing Models

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## ATM 1y call: Black-Scholes vs Monte Carlo + delta-hedge error

AAPL spot 346, sigma from 2018–2026 daily returns, r=DGS3MO. BS 48.62 vs MC 50.61 ± 1.82 (Problem 9.4.2: ~10,221,003 sims for ±$0.05 at 95%). Daily delta hedging of a short call: terminal P&L mean +0.01, std 2.25 — discrete hedging error is the price of the replication insight (continuous rebalancing would zero it).

| quantity | value |
|---|---|
| BS price | 48.62 |
| MC price | 50.61 |
| MC std err | 1.82 |
| sims for ±0.05 (95%) | 10,221,003 |
| hedge P&L std | 2.25 |

Strategies: `clm9_bs_hedge`
