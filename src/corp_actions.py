"""Manual corporate-action rulings shared by all backtests.

Every ≥5x overnight move the strategies touch needs a ruling: price data
alone cannot price bankruptcies, mergers, or split-plus-dump combos.
Actions: "cancelled" (-100% terminal), "keep" (tradeable), "exclude"
(drop name), ("split", N) (1:N reverse splice).
"""

import pandas as pd

MANUAL_RULINGS = {
    # Verified forward splits whose opens landed 0.5-4% off exact 1/N with
    # <4x volume (detector misses); overnight ratios eyeballed in raw SIP bars.
    ("FTNT", "2022-06-23"): ("split", "forward", 5),
    ("ISRG", "2021-10-05"): ("split", "forward", 3),
    ("TSLA", "2022-08-25"): ("split", "forward", 3),
    ("NEE", "2020-10-27"): ("split", "forward", 4),
    ("NDAQ", "2022-08-29"): ("split", "forward", 3),
    ("TPL", "2024-03-27"): ("split", "forward", 3),
    ("ANET", "2024-12-04"): ("split", "forward", 4),
    ("DXCM", "2022-06-13"): ("split", "forward", 4),
    ("EW", "2020-06-01"): ("split", "forward", 3),
    ("ACGL", "2018-06-21"): ("split", "forward", 3),
    ("CVNA", "2026-05-08"): ("split", "forward", 5),
    # DowDuPont breakup splice (+149% 2019-06-03) plus Qnity spinoff
    # (-58% 2025-11-03) and a +195% print 2026-06-24: unresolvable, drop.
    ("DD", "2019-06-03"): "exclude",
}


def manual_split_events(tickers=None):
    """Manually-ruled splits as an events frame (same shape as detect_splits)."""
    rows = []
    for (t, d), a in MANUAL_RULINGS.items():
        if not (isinstance(a, tuple) and a[0] == "split"):
            continue
        if tickers is not None and t not in tickers:
            continue
        if tickers is not None and t not in tickers:
            continue
        kind, ratio = ("reverse", a[1]) if len(a) == 2 else (a[1], a[2])
        rows.append({"ticker": t, "d": pd.Timestamp(d).date(), "kind": kind,
                     "ratio": ratio, "overnight": None, "pre_close": None})
    return pd.DataFrame(rows, columns=["ticker", "d", "kind", "ratio", "overnight", "pre_close"])


def vetted_events(raw):
    """Auto-detected splits minus ruled dates, plus manual split rulings."""
    from src.splits import detect_splits

    ev = detect_splits(raw)
    ruled = {(t, pd.Timestamp(d).date()) for (t, d) in MANUAL_RULINGS}
    if len(ev):
        ev = ev[[(t, d) not in ruled for t, d in zip(ev["ticker"], ev["d"])]]
    man = manual_split_events()
    man = man[[(t, d) in ruled for t, d in zip(man["ticker"], man["d"])]]
    return pd.concat([ev, man], ignore_index=True) if len(man) else ev
