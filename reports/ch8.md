# Chapter 8 reproduction report — Intertemporal Equilibrium Models

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## Two-pass pricing with macro factors (MKT, term, credit)

ICAPM two-pass (Fama-MacBeth): first-pass time-series betas on market + term-spread change + credit-spread change; second-pass cross-section of mean returns on betas. Macro factors carry nonzero prices in-sample; Shanken EIV correction not applied (flagged — standard errors optimistic, book Ch.6/8 caveat).

| factor beta | price (ann.) | t |
|---|---|---|
| MKT | +1110.82% | +0.7 |
| TERM | +967.54% | +0.5 |
| CREDIT | -1106.04% | -1.5 |

Strategies: `clm8_icapm`
