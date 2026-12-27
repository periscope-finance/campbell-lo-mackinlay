"""Split detection + backward adjustment for raw SIP closes.

NVDA 10:1 (Jun-10-2024) prints raw in prices.daily_price, so any multi-day
hold must adjust. Detector: overnight open/prev-close near a round ratio
(forward 1/N or reverse N:1) plus a volume spike. Every detection is
returned for logging; at our scale each event is eyeballed once.
"""

import numpy as np
import pandas as pd

from src.data import load_daily

# Extended vs the pole copy: SPX survivors include 25:1 (BKNG), 50:1 (CMG)
# splits the sparse inherited grid missed, leaving -95% artifact returns.
FORWARD_N = list(range(2, 61)) + [100]
# Reverse grids are open-ended: any integer 2..200 (QCLS did 1:23 to clear $5).


def _nearest_rev_int(o):
    n = int(round(o))
    return n if 2 <= n <= 200 else None


def detect_splits(df):
    """df: long bars with ticker,d,open,close,volume. Returns event rows."""
    events = []
    for ticker, g in df.groupby("ticker"):
        g = g.sort_values("d").reset_index(drop=True)
        prev_close = g["close"].shift(1)
        overnight = g["open"] / prev_close
        med_vol = g["volume"].rolling(63, min_periods=20).median()
        for i in range(1, len(g)):
            o = overnight.iloc[i]
            if not np.isfinite(o) or prev_close.iloc[i] <= 0:
                continue
            if prev_close.iloc[i] < 0.10:
                continue  # sub-penny noise (BNCWW $0.01 warrant printed "5:1") —
                # real sub-$0.10 reverse splits still fail closed via rulings
            cand = None
            exact = False
            if o < 0.6:
                n = min(FORWARD_N, key=lambda n: abs(o - 1.0 / n))
                relerr = abs(o - 1.0 / n) / (1.0 / n)
                if relerr < 0.03:
                    cand = ("forward", n, 1.0 / n)
                    exact = relerr < 0.02  # mechanical open, as reverse below
            elif o > 1.5:
                n = _nearest_rev_int(o)
                relerr = abs(o - n) / n if n else 1.0
                if n and relerr < 0.03:
                    cand = ("reverse", n, float(n))
                    # Near-exact large ratios are mechanical (NSPR 1:50 opened
                    # $7.00 on $0.14 with no volume spike); news never prints
                    # within 0.5% of 5x+. Small ratios keep the volume gate.
                    exact = n >= 5 and relerr < 0.02
            if cand and (exact or g["volume"].iloc[i] > 4.0 * med_vol.iloc[i]):
                kind, n, factor = cand
                events.append(
                    {"ticker": ticker, "d": g["d"].iloc[i], "kind": kind,
                     "ratio": n, "overnight": round(float(o), 4),
                     "pre_close": round(float(prev_close.iloc[i]), 2)}
                )
    return pd.DataFrame(events)


def apply_splits(close_px, events):
    """Backward-adjust a price panel: pre-ex prices × cumulative factor."""
    adj = close_px.copy()
    for _, e in events.iterrows():
        t = e["ticker"]
        if t not in adj.columns:
            continue
        factor = 1.0 / e["ratio"] if e["kind"] == "forward" else float(e["ratio"])
        mask = [d < e["d"] for d in adj.index]
        adj.loc[mask, t] = adj.loc[mask, t] * factor
    return adj


def load_adjusted(tickers, start=None, end=None):
    df = load_daily(tickers, start, end, cols=("open", "close", "volume"))
    events = detect_splits(df)
    px = df.pivot(index="d", columns="ticker", values="close").sort_index()
    return px, events
