"""Ch.5 CAPM + Ch.6 multifactor: time-series regressions and the GRS test.

GRS (Gibbons-Ross-Shanken) F-statistic for joint zero alphas, printed form:
F = (T-N-K)/(N(T-K)) * (a' Sigma^-1 a) / (1 + mu_m' Omega^-1 mu_m)
with Sigma = residual covariance, Omega = factor covariance (market only
for CAPM; multivariate form for multifactor with factor means/cov).
statsmodels OLS per asset with HAC errors for betas.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import f as f_dist


def time_series_regressions(rets, factors):
    """rets: DataFrame excess returns; factors: DataFrame of factor returns.
    Returns per-asset alpha, betas, HAC t-stats."""
    X = sm.add_constant(factors)
    out = {}
    common = rets.index.intersection(factors.index)
    for c in rets.columns:
        y = rets.loc[common, c].dropna()
        Xc = X.loc[y.index]
        res = sm.OLS(y, Xc).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out[c] = {"alpha": float(res.params.iloc[0]), "alpha_t": float(res.tvalues.iloc[0]),
                  "betas": [float(v) for v in res.params.iloc[1:]]}
    return out


def grs_test(alphas, resid_cov, factor_means, factor_cov, T, N, K):
    """GRS F-test of joint zero alphas. Returns (F, p-value)."""
    a = np.asarray(alphas, dtype=float)
    Sig_inv = np.linalg.inv(resid_cov)
    Om_inv = np.linalg.inv(factor_cov)
    num = float(a @ Sig_inv @ a) * T  # Wald scaling: Var(alpha_hat) ~ Sigma/T
    den = 1.0 + float(factor_means @ Om_inv @ factor_means)
    F = ((T - N - K) / (N * (T - K))) * (num / den)
    p = float(f_dist.sf(F, N, T - N - K))
    return float(F), p


def factor_regressions(rets, factors):
    """Residuals + alphas from multivariate factor model (for GRS inputs)."""
    X = sm.add_constant(factors)
    common = rets.index.intersection(factors.index)
    alphas, resids = [], {}
    for c in rets.columns:
        y = rets.loc[common, c].dropna()
        res = sm.OLS(y, X.loc[y.index]).fit()
        alphas.append(float(res.params.iloc[0]))
        resids[c] = pd.Series(res.resid, index=y.index)
    R = pd.DataFrame(resids).dropna()
    return np.array(alphas), R.cov().to_numpy(), R


def market_factor(ew_ret, rf):
    return (ew_ret - rf).dropna()


def sort_spread_factor(chars, rets, hi_q=0.7, lo_q=0.3):
    """Value-weighted-ish equal-weight spread: top tercile minus bottom on char."""
    hi = chars.quantile(hi_q, axis=1)
    lo = chars.quantile(lo_q, axis=1)
    w_hi = (chars >= hi.values[:, None]).astype(float)
    w_lo = (chars <= lo.values[:, None]).astype(float)
    f_hi = (w_hi * rets).sum(axis=1) / w_hi.sum(axis=1).replace(0, np.nan)
    f_lo = (w_lo * rets).sum(axis=1) / w_lo.sum(axis=1).replace(0, np.nan)
    return (f_hi - f_lo).dropna()
