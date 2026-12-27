"""Ch.3 Microstructure (Roll spread, nonsynchronous trading) + Ch.4 Event study.

Roll (1984): implied spread s = 2*sqrt(-Cov(r_t, r_{t+1})) when covariance
negative (daily closes approximate the trade-price model — flagged: book
uses intraday trades; daily close-to-close covariances mix bounce with
stale pricing). Nonsynchronous: average lead-lag cross-correlation of each
stock with the EW index (Lo-MacKinlay thin-trading logic).

Event study (Ch.4): market model estimated [-120,-11], CAR over [-1,+1]
around earnings dates; standardized CAR t-stats per book Eq. 4.4.22-24 form.
"""

import numpy as np
import pandas as pd


def roll_spreads(rets, top_n=10):
    """Per-ticker Roll implied spread / price. Returns sorted Series (desc)."""
    out = {}
    for c in rets.columns:
        r = rets[c].dropna()
        cov = float(np.cov(r.iloc[:-1], r.iloc[1:])[0, 1]) if len(r) > 100 else np.nan
        out[c] = 2 * np.sqrt(-cov) if cov < 0 else 0.0
    return pd.Series(out).sort_values(ascending=False)


def lead_lag_corr(rets, market, lags=(1, 2, 3)):
    """Mean corr(stock_t, market_{t-lag}) across names, per lag."""
    m = pd.Series(market).reindex(rets.index).ffill()
    out = {}
    for lag in lags:
        cs = []
        for c in rets.columns[:200]:
            x = rets[c].dropna()
            mm = m.reindex(x.index).shift(lag)
            j = pd.concat([x.rename("x"), mm.rename("m")], axis=1).dropna()
            if len(j) > 200:
                cs.append(j["x"].corr(j["m"]))
        out[lag] = float(np.nanmean(cs))
    return out


def event_study(px, rets, market_ret, events, est_window=(-120, -11), event_window=(-1, 1)):
    """events: DataFrame with columns [ticker, date] (earnings). Market model
    per event on estimation window; CAR over event window; standardized t."""
    mkt = pd.Series(market_ret)
    cars, scars = [], []
    idx = px.index
    pos_of = {d: i for i, d in enumerate(idx)}
    for _i, ev in events.iterrows():
        tkr, d = ev["ticker"], ev["date"]
        if tkr not in px.columns or d not in pos_of:
            continue
        t0 = pos_of[d]
        lo, hi = t0 + est_window[0], t0 + est_window[1] + 1
        if lo < 0 or t0 + event_window[1] >= len(idx):
            continue
        y = rets[tkr].iloc[lo:hi]
        x = mkt.iloc[lo:hi]
        j = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
        if len(j) < 60:
            continue
        X = np.column_stack([np.ones(len(j)), j["x"].to_numpy()])
        beta, *_ = np.linalg.lstsq(X, j["y"].to_numpy(), rcond=None)
        resid_sd = float(np.std(j["y"] - X @ beta, ddof=2))
        elo, ehi = t0 + event_window[0], t0 + event_window[1] + 1
        ar = []
        for t in range(elo, ehi):
            ar.append(float(rets[tkr].iloc[t]) - (beta[0] + beta[1] * float(mkt.iloc[t])))
        car = float(np.sum(ar))
        # prediction-error variance inflation (book Eq. 4.4.x): approx sqrt(len) sigma (small window)
        scar = car / (resid_sd * np.sqrt(len(ar))) if resid_sd > 0 else np.nan
        cars.append(car); scars.append(scar)
    cars = np.array(cars); scars = np.array(scars)
    n = len(cars)
    return {"n_events": n, "mean_car": float(np.mean(cars)) if n else np.nan,
            "t_car": float(np.mean(cars) / (np.std(cars, ddof=1) / np.sqrt(n))) if n > 1 else np.nan,
            "mean_scar": float(np.nanmean(scars)) if n else np.nan,
            "pct_pos": float(np.mean(cars > 0)) if n else np.nan}
