"""Ch.2 Predictability: variance ratios, long-horizon regressions, normality.

VR(q) overlapping estimator (Lo-MacKinlay): VR(q) = Var(r_t(q)) / (q Var(r_t))
on demeaned log returns; homoskedastic z*(q) statistic with the printed
asymptotic variance phi(q) = 2(2q-1)(q-1)/(3qT) (Ch.2 Eq. 2.3.x form).
Long-horizon regressions via statsmodels OLS with HAC (Newey-West) errors.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm


def variance_ratio(r, q):
    r = pd.Series(r).dropna().to_numpy()
    n = len(r)
    mu = r.mean()
    var1 = np.sum((r - mu) ** 2) / (n - 1)
    rq = np.array([r[i:i + q].sum() for i in range(n - q + 1)])
    muq = q * mu
    varq = np.sum((rq - muq) ** 2) / (n - q + 1)
    vr = varq / (q * var1)
    # homoskedastic asymptotic std of VR(q)-1: sqrt(phi(q)), phi = 2(2q-1)(q-1)/(3 q n)
    phi = 2 * (2 * q - 1) * (q - 1) / (3 * q * n)
    z = (vr - 1) / np.sqrt(phi)
    return {"q": q, "VR": float(vr), "z_star": float(z), "n": n}


def long_horizon_regression(fwd_ret, predictor, horizon):
    """fwd_ret: h-period cumulative return aligned at t; predictor at t.
    OLS with Newey-West HAC (lags=horizon) — statsmodels."""
    df = pd.concat([pd.Series(fwd_ret).rename("y"), pd.Series(predictor).rename("x")], axis=1).dropna()
    X = sm.add_constant(df["x"])
    res = sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": horizon})
    return {"coef": float(res.params.iloc[1]), "t_hac": float(res.tvalues.iloc[1]),
            "r2": float(res.rsquared), "n": int(res.nobs)}


def normality_stats(r):
    from scipy.stats import skew, kurtosis

    r = pd.Series(r).dropna()
    n = len(r)
    sk = float(skew(r))
    ku = float(kurtosis(r))  # excess
    # Jarque-Bera via statsmodels (proper lib)
    jb_stat, jb_p, _s, _k = sm.stats.jarque_bera(r)
    student_range = float((r.max() - r.min()) / r.std())
    return {"skew": sk, "excess_kurtosis": ku, "jarque_bera_p": float(jb_p),
            "studentized_range": student_range, "n": n}
