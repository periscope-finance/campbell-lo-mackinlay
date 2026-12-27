# Chapter 4 reproduction report — Event-Study Analysis

Book: Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton 1997).

## Market-model CAR [-1,+1] around 10-Q/10-K filings

Event study on 12569 filing-date events (sec_fsds 10-Q/10-K `filed` dates, 12 mega-caps): mean CAR +0.03%, cross-sectional t +0.60, mean standardized CAR +0.01, 50% positive. Filing date is a noisy proxy for announcement time (after-close filings, 10-Q lag), so the CAR mixes pre-announcement drift — machinery per Ch.4 (market model [-120,-11], standardized statistics), attenuated signal vs true announcement studies.

| quantity | value |
|---|---|
| events | 12569 |
| mean CAR | +0.03% |
| t (cross-sectional) | +0.60 |
| mean standardized CAR | +0.01 |
| share positive | 50% |

Strategies: `clm4_event_study`
