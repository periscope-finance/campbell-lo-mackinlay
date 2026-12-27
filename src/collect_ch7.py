"""Ch.7 Present-value relations (tier B): price-only PV proxy + variance bounds."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.filters.hp_filter import hpfilter

from src.strategies.features import align_panel

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch7_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    ew = rets.mean(axis=1).fillna(0)
    logp = np.log((1 + ew).cumprod())
    # price-only fundamental proxy: HP trend of log price (flagged substitute for dividend fundamental)
    _cyc, trend = hpfilter(logp, lamb=1600 * 21 ** 2)
    gap = (logp - trend)
    fwd5y = logp.shift(-252 * 3) - logp  # 3y ahead (panel length limits 5y)
    df = pd.DataFrame({"y": fwd5y, "x": gap}).dropna()
    res = sm.OLS(df["y"], sm.add_constant(df["x"])).fit(cov_type="HAC", cov_kwds={"maxlags": 252})
    # variance bound flavor: Var(p) vs Var(trend fundamental)
    var_ratio = float(np.var(logp) / np.var(trend)) if np.var(trend) > 0 else np.nan
    sections = [{
        "key": "pv_proxy",
        "title": "Present-value proxy: returns on price-trend gap (tier B, no dividends)",
        "narrative": (
            f"Campbell-Shiller needs dividends (estate panel has none; sec_fsds dividend aggregates "
            f"are annual/firm-level — flagged B). Price-only version: 3y-ahead log return on HP-trend "
            f"gap of log price: slope {res.params.iloc[1]:+.2f}, HAC t {res.tvalues.iloc[1]:+.2f}, "
            f"R² {res.rsquared:.3f}. Var(log p)/Var(trend) = {var_ratio:.2f} > 1 — Shiller-style "
            "excess volatility flavor: prices move more than the smoothed fundamental proxy. "
            "Sign/magnitude only; not the book's dividend-based decomposition."
        ),
        "table": {"headers": ["quantity", "value"],
                  "rows": [["slope (3y ret on gap)", f"{res.params.iloc[1]:+.2f}"],
                           ["HAC t", f"{res.tvalues.iloc[1]:+.2f}"], ["R²", f"{res.rsquared:.3f}"],
                           ["Var(log p)/Var(trend)", f"{var_ratio:.2f}"]]},
        "notes": ["clm7_present_value"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch7", "rulings": []},
            "chapter": 7, "title": "Present-Value Relations", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
