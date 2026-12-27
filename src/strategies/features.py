"""Shared feature builder (Ch.4 alpha factor set, price/vol/liquidity only).

Estate substitution: book uses fundamentals too (value/quality); the daily
panel cache holds prices/volume only — fundamentals-based factors are
flagged absent rather than approximated. Features lagged one day (no
look-ahead): signal at t uses data through t, traded at t+1 close-to-close.
"""

import numpy as np
import pandas as pd


def align_panel(px, rets, dv):
    """Align cache frames (rets has one fewer row) onto the px date index."""
    px = px.copy(); px.index = pd.to_datetime(px.index)
    rets = rets.copy(); rets.index = pd.to_datetime(rets.index); rets = rets.reindex(px.index)
    dv = dv.copy(); dv.index = pd.to_datetime(dv.index); dv = dv.reindex(px.index).ffill()
    return px, rets, dv


def build_features(px, rets, dv):
    """px/rets/dv: date-indexed frames. Returns dict of feature frames (lagged 1d)."""
    logp = np.log(px)
    mom21 = logp.diff(21)
    mom63 = logp.diff(63)
    mom252_21 = logp.shift(21) - logp.shift(252)
    rev5 = logp.diff(5)
    vol21 = rets.rolling(21).std()
    vol63 = rets.rolling(63).std()
    liq21 = np.log(dv.rolling(21).median())
    rsi_like = rets.rolling(14).mean() / (rets.rolling(14).std() + 1e-12)
    feats = {
        "mom21": mom21, "mom63": mom63, "mom252_21": mom252_21,
        "rev5": rev5, "vol21": vol21, "vol63": vol63,
        "logdollarvol21": liq21, "mom_vol": rsi_like,
    }
    return {k: v.shift(1) for k, v in feats.items()}


def forward_returns(px, horizon=21):
    """Cumulative return from t to t+horizon, aligned to signal date t."""
    return px.shift(-horizon) / px - 1


def ic_series(factor, fwd):
    """Daily cross-sectional Spearman IC (scipy, proper lib)."""
    from scipy.stats import spearmanr

    ics = {}
    f = factor.stack(); y = fwd.stack()
    df = pd.DataFrame({"f": f, "y": y}).dropna()
    for d, g in df.groupby(level=0):
        if len(g) > 20:
            r, _ = spearmanr(g["f"], g["y"])
            ics[d] = r
    return pd.Series(ics)


def long_short_returns(factor, rets, q=0.1, cost_bps=5.0):
    """Decile long-short next-day returns with turnover cost (vectorized)."""
    sig = factor.shift(0)  # factor already lagged by builder
    hi = sig.quantile(1 - q, axis=1)
    lo = sig.quantile(q, axis=1)
    w_long = (sig >= hi.values[:, None]).astype(float)
    w_short = -(sig <= lo.values[:, None]).astype(float)
    w = w_long + w_short
    w = w.div(w.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    gross = (w * rets).sum(axis=1)
    turn = w.diff().abs().sum(axis=1) / 2
    net = gross - turn * cost_bps / 1e4
    return net, gross, turn
