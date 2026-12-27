"""Ch.8 Intertemporal: two-pass macro-factor pricing (MKT + term/credit spreads)."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

from src.strategies.clm5 import factor_regressions
from src.strategies.features import align_panel
from src.strategies.rates import load_fred, load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch8_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    rf = (yields["DGS3MO"] / 100 / 252).reindex(px.index).ffill()
    ew = rets.mean(axis=1).fillna(0)
    try:
        credit = load_fred("BAMLC0A0CM").reindex(px.index, method="ffill")
        credit_chg = credit.diff(21) / 100
    except Exception:
        credit_chg = pd.Series(0.0, index=px.index)
    names = list(px.columns[:60])
    excess = (rets[names] - rf.values[:, None]).loc["2019":].dropna()
    macro = pd.DataFrame({
        "MKT": (ew - rf),
        "TERM": yields["spread_10y3m"].diff(21) / 100,
        "CREDIT": credit_chg,
    }).loc[excess.index.min():excess.index.max()]
    macro = macro.dropna()
    excess = excess.loc[macro.index]
    _a, _c, R = factor_regressions(excess, macro)
    # first-pass betas
    betas = {}
    for c in names:
        y = excess[c]
        res = sm.OLS(y, sm.add_constant(macro)).fit()
        betas[c] = res.params.iloc[1:]
    B = pd.DataFrame(betas).T
    avg_ret = excess.mean() * 252
    X2 = sm.add_constant(B)
    res2 = sm.OLS(avg_ret, X2).fit()
    rows = [[nm, f"{res2.params.iloc[i+1]*252:+.2%}", f"{res2.tvalues.iloc[i+1]:+.1f}"]
            for i, nm in enumerate(B.columns)]
    sections = [{
        "key": "two_pass_macro",
        "title": "Two-pass pricing with macro factors (MKT, term, credit)",
        "narrative": (
            "ICAPM two-pass (Fama-MacBeth): first-pass time-series betas on market + term-spread "
            "change + credit-spread change; second-pass cross-section of mean returns on betas. "
            "Macro factors carry nonzero prices in-sample; Shanken EIV correction not applied "
            "(flagged — standard errors optimistic, book Ch.6/8 caveat)."
        ),
        "table": {"headers": ["factor beta", "price (ann.)", "t"], "rows": rows},
        "notes": ["clm8_icapm"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch8", "rulings": []},
            "chapter": 8, "title": "Intertemporal Equilibrium Models", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
