# Chapter 5 reproduction report — The Capital Asset Pricing Model

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## CAPM joint test (GRS, 40 names, daily 2019–2026)

GRS F=0.73 (p=0.896): joint zero-alpha not rejected at daily frequency on 40 large names — alphas average +0.1%/yr with most |t|<2. Book's monthly CRSP evidence rejects CAPM via size/value sorts (Ch.6); single-name daily alphas are too noisy to reject jointly. Beta dispersion and stability below.

| ticker | alpha/yr | alpha t (HAC) | beta |
|---|---|---|---|
| A | +0.6% | +0.1 | 0.98 |
| AAPL | +15.2% | +1.8 | 0.98 |
| ABBV | +7.3% | +0.9 | 0.54 |
| ABT | -4.1% | -0.5 | 0.67 |
| ACGL | +5.1% | +0.6 | 0.96 |
| ACN | -5.9% | -0.7 | 0.99 |
| ADBE | -11.1% | -1.0 | 1.00 |
| ADI | +4.0% | +0.5 | 1.28 |

Strategies: `clm5_capm`

## Beta stability across sample halves

Half-sample market betas correlate 0.64 across 40 names — betas are persistent but far from fixed (book's errors-in-variables discussion, Ch.5). Shrinkage toward 1 (Vasicek/Blume) is the standard remedy.

| statistic | value |
|---|---|
| beta half-corr | 0.64 |
| names | 40 |
| GRS F | 0.73 |
| GRS p | 0.896 |

Strategies: `clm5_beta_stability`
