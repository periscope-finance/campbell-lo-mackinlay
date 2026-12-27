# Chapter 6 reproduction report — Multifactor Pricing Models

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## CAPM vs multifactor joint alpha tests (100 names)

Observable factors (book Ch.6): market + momentum/vol/liquidity sort spreads (estate proxies for SMB/HML — flagged, no fundamentals sorts). GRS: CAPM-only F=0.64 (p=0.998) vs multifactor F=0.84 (p=0.866); mean |alpha| shrinks by factor 0.94. Additional factors help but do not fully zero the alphas on price-sorted factors — the book's Fama-French evidence needs book-to-market sorts.

| model | GRS F | p-value | mean |alpha|/yr |
|---|---|---|---|
| CAPM (MKT) | 0.64 | 0.998 | 7.9% |
| Multifactor (4) | 0.84 | 0.866 | 7.4% |

Strategies: `clm6_multifactor`
