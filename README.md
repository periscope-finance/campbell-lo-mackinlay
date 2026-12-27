# campbell-lo-mackinlay

Every method in Campbell, Lo & MacKinlay, *The Econometrics of Financial Markets* (Princeton UP 1997),
mapped then backtested one by one — same pattern as [lopez-prado-afml](../lopez-prado-afml),
[jansen-ml4t](../jansen-ml4t), and [lipton-hydrodynamics](../lipton-hydrodynamics).

Source: our own bookshelf ingest (`9781400830213`): 12 chapters + appendix.

## Status

Complete: 19-entry tier map (`STRATEGIES.md` + `src/registry.py`), all 12 chapters tested
(`src/collect_ch*.py` -> `reports/ch*_data.json` + `ch*.md`), unit tests in `tests/`, web Backtests
tile published. Data: estate SPX daily panel (2018+, survivorship-biased), FRED Treasury yields,
SEC filing dates (sec_fsds). statsmodels is the primary econometrics library.
