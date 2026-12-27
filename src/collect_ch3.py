"""Ch.3 Microstructure: Roll spreads (daily approx) + nonsynchronous lead-lag."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm34 import lead_lag_corr, roll_spreads
from src.strategies.features import align_panel

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch3_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    spreads = roll_spreads(rets)
    priced = spreads / px.iloc[-1].reindex(spreads.index)
    ll = lead_lag_corr(rets, rets.mean(axis=1).fillna(0))
    top = priced.sort_values(ascending=False).head(8)
    rows_spread = [[t, f"{v:.2%}"] for t, v in top.items()]
    rows_ll = [[str(k), f"{v:+.3f}"] for k, v in ll.items()]
    sections = [
        {
            "key": "roll_spreads",
            "title": "Roll (1984) implied spreads from daily closes (tier B approx)",
            "narrative": (
                "s = 2√(−Cov(r_t,r_{t+1})) on daily closes — the book's estimator needs intraday "
                "trade prices; daily covariances mix bid-ask bounce with stale pricing, so these "
                "are upper-bound-flavored approximations (most names: bond-quote bounce ≈ 0, "
                "covariance ≥ 0 → implied spread 0). Top implied spreads concentrate in small/"
                "illiquid names as theory predicts."
            ),
            "table": {"headers": ["ticker", "implied spread / price"], "rows": rows_spread},
            "notes": ["clm3_roll_spread"],
        },
        {
            "key": "nonsync",
            "title": "Nonsynchronous trading: lead-lag correlations with index",
            "narrative": (
                "Mean corr(stock_t, index_{t−k}) across 200 names: positive at lag 1 decaying — "
                "stale pricing / nonsynchronous trading signature (Lo-MacKinlay). Modern liquid "
                "SPX names trade synchronously, so magnitudes are small vs the book's 1962–94 CRSP."
            ),
            "table": {"headers": ["lag (days)", "mean corr"], "rows": rows_ll},
            "notes": ["clm3_nonsync"],
        },
    ]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch3", "rulings": []},
            "chapter": 3, "title": "Market Microstructure", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
