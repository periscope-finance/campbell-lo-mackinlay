"""Shared daily panel: split-adjusted SPX prices, returns, dollar volume.

Mirrors palomar-portfolio-opt's loader: current SPX constituents with
>=99% bar coverage over the window (survivorship bias, same caveat as
every estate build), backward split-adjusted closes for returns.
"""

import pandas as pd

from src.corp_actions import MANUAL_RULINGS, vetted_events
from src.data import connect, load_daily
from src.splits import apply_splits

START, END = "2018-01-01", "2026-12-24"
COVERAGE = 0.99


def load_spx_panel(start=START, end=END, coverage=COVERAGE):
    """Returns (px, rets, dollarvol, events, vol): split-adjusted close panel,
    daily simple returns, close*volume panel, vetted split events, raw
    share-volume panel."""
    with connect() as conn:
        tickers = pd.read_sql(
            "SELECT symbol FROM ref.sp500_constituent ORDER BY symbol", conn
        )["symbol"].tolist()
    raw = load_daily(tickers, start, end, cols=("open", "close", "volume"))
    ev = vetted_events(raw)
    px = raw.pivot(index="d", columns="ticker", values="close").sort_index()
    px = apply_splits(px, ev)
    vol = raw.pivot(index="d", columns="ticker", values="volume").sort_index()
    excluded = {t for (t, _d), a in MANUAL_RULINGS.items() if a == "exclude"}
    keep = [t for t in px.columns if px[t].count() / len(px) >= coverage and t not in excluded]
    px = px[keep].ffill().dropna()
    rets = px.pct_change().dropna()
    dollarvol = (px * vol[px.columns]).reindex(px.index).ffill()
    volp = vol[px.columns].reindex(px.index).ffill()
    return px, rets, dollarvol, ev, volp


def describe(px, rets, ev=None):
    return {
        "n_tickers": int(px.shape[1]),
        "start": str(px.index.min()),
        "end": str(px.index.max()),
        "n_days": int(len(px)),
        "split_events": int(len(ev)) if ev is not None else 0,
    }
