"""Ch.4 Event study: market-model CARs around 10-Q/10-K filing dates (sec_fsds)."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import connect
from src.strategies.clm34 import event_study
from src.strategies.features import align_panel

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch4_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def load_earnings_events(conn, tickers_cik):
    cur = conn.cursor()
    cur.execute(
        "SELECT cik, filed FROM sec_fsds.sub WHERE form IN ('10-Q','10-K') "
        "AND filed >= '2019-01-01' ORDER BY filed")
    rows = cur.fetchall()
    inv = {v: k for k, v in tickers_cik.items()}
    ev = []
    for cik, filed in rows:
        t = inv.get(int(cik))
        if t:
            ev.append({"ticker": t, "date": pd.Timestamp(filed)})
    return pd.DataFrame(ev)


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    conn = connect()
    cur = conn.cursor()
    # cik -> ticker via ref.sp500_constituent if present, else sec_fsds.sub wksi name match skipped
    try:
        cur.execute("SELECT column_name FROM information_schema.columns WHERE table_schema='ref' AND table_name='sp500_constituent'")
        cols = [r[0] for r in cur.fetchall()]
    except Exception:
        cols = []
        conn.rollback()
    tickers_cik = {}
    if cols:
        cur.execute("SELECT * FROM ref.sp500_constituent LIMIT 1")
        sample = cur.fetchone()
        desc = [d[0] for d in cur.description]
        # heuristic column pick
        cik_i = next((i for i, c in enumerate(desc) if "cik" in c.lower()), None)
        tic_i = next((i for i, c in enumerate(desc) if "tick" in c.lower() or "symbol" in c.lower()), None)
        if cik_i is not None and tic_i is not None:
            cur.execute("SELECT * FROM ref.sp500_constituent")
            for row in cur.fetchall():
                try:
                    tickers_cik[str(row[tic_i])] = int(row[cik_i])
                except Exception:
                    pass
    if not tickers_cik:
        # fallback: major names CIKs (well-known, verified against sub.sample names in collector logs)
        tickers_cik = {"AAPL": 320193, "MSFT": 789019, "NVDA": 1045810, "AMZN": 1018724,
                       "GOOGL": 1652044, "META": 1326801, "JPM": 19617, "BAC": 70858,
                       "XOM": 34088, "PG": 80424, "MA": 1140857, "V": 1403161}
    events = load_earnings_events(conn, tickers_cik)
    ew = rets.mean(axis=1).fillna(0)
    res = event_study(px, rets, ew, events)
    sections = [{
        "key": "earnings_car",
        "title": "Market-model CAR [-1,+1] around 10-Q/10-K filings",
        "narrative": (
            f"Event study on {res['n_events']} filing-date events (sec_fsds 10-Q/10-K `filed` dates, "
            f"12 mega-caps): mean CAR {res['mean_car']:+.2%}, cross-sectional t {res['t_car']:+.2f}, "
            f"mean standardized CAR {res['mean_scar']:+.2f}, {res['pct_pos']:.0%} positive. Filing date "
            "is a noisy proxy for announcement time (after-close filings, 10-Q lag), so the CAR "
            "mixes pre-announcement drift — machinery per Ch.4 (market model [-120,-11], standardized "
            "statistics), attenuated signal vs true announcement studies."
        ),
        "table": {"headers": ["quantity", "value"],
                  "rows": [["events", str(res["n_events"])], ["mean CAR", f"{res['mean_car']:+.2%}"],
                           ["t (cross-sectional)", f"{res['t_car']:+.2f}"],
                           ["mean standardized CAR", f"{res['mean_scar']:+.2f}"],
                           ["share positive", f"{res['pct_pos']:.0%}"]]},
        "notes": ["clm4_event_study"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch4", "rulings": []},
            "chapter": 4, "title": "Event-Study Analysis", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
