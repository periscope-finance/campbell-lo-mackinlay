"""Ch.10 expectations theory, Ch.11 Vasicek fit, Ch.12 nonlinearities.

Ch.10: Fama-Bliss style regression: excess holding return on 10y bond
(approx via yield change) regressed on forward-spot spread; expectations
hypothesis predicts slope 1 (book Eq. 10.2.16 form).
Ch.11: Gaussian OU/Vasicek MLE on short rate (scipy) + affine curve RMSE.
Ch.12: Hamilton Markov switching (statsmodels MarkovAutoregression),
EGARCH vs GARCH (arch), MLP lagged-return forecast (Problem 12.2),
kernel-ridge beta vs OLS beta (Problem 12.3).
"""

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from arch import arch_model
from scipy.optimize import minimize
from scipy.stats import norm

warnings.filterwarnings("ignore")


def expectations_regression(y10, y3m, horizon_years=10):
    """Regress realized excess return proxy on forward spread.
    f_t = (10*y10 - 0.25*y3m)/9.75 (approx 9.75y forward); excess holding
    return over dt approx -(duration)*(dy10) + (y10-y3m)*dt... simplified to
    the book's regression using yield changes: dx = -(dy10)*D + spread*dt.
    We run the cleaner predictive form: change in 10y yield on spread.
    """
    df = pd.DataFrame({"y10": y10, "y3m": y3m}).dropna()
    fwd = (horizon_years * df["y10"] - 0.25 * df["y3m"]) / (horizon_years - 0.25)
    spread = fwd - df["y3m"]
    # monthly aggregation for the regression (book uses monthly)
    m = pd.DataFrame({"spread": spread, "dy10": df["y10"].diff()}).dropna()
    m = m.resample("ME").last()
    y = (-m["dy10"] * 7.5 + m["spread"] / 100 * (1 / 12)).dropna()  # duration-7.5 excess return proxy
    x = m.loc[y.index, "spread"] / 100
    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 12})
    return {"coef_on_spread": float(res.params.iloc[1]), "t": float(res.tvalues.iloc[1]),
            "r2": float(res.rsquared), "n": int(res.nobs)}


def fit_vasicek_ou(y, dt=1 / 252):
    """Exact Gaussian OU MLE on short-rate series (scipy)."""
    y = np.asarray(pd.Series(y).dropna(), dtype=float)

    def nll(p):
        kappa, theta, eps = p
        if kappa <= 0 or eps <= 0:
            return 1e12
        mu = theta + (y[:-1] - theta) * np.exp(-kappa * dt)
        var = eps**2 * (1 - np.exp(-2 * kappa * dt)) / (2 * kappa)
        return -float(np.sum(norm.logpdf(y[1:], loc=mu, scale=np.sqrt(var))))

    res = minimize(nll, x0=np.array([0.3, float(y.mean()), float(y.std() * np.sqrt(252))]),
                   bounds=[(0.05, 5.0), (0.0, 0.12), (0.0005, 0.20)], method="L-BFGS-B")
    kappa, theta, eps = [float(v) for v in res.x]
    return {"kappa": kappa, "theta": theta, "eps": eps, "half_life_years": float(np.log(2) / kappa)}


def vasicek_curve_rmse(yields_by_mat, mats, kappa, theta, eps, r0):
    """Affine Vasicek curve vs observed yields at given maturities (mean abs err)."""
    def model_yield(T):
        B = (1 - np.exp(-kappa * T)) / kappa
        A = (theta - eps**2 / (2 * kappa**2)) * (B - T) + eps**2 * B**2 / (4 * kappa)
        return -(A - B * r0) / T

    errs = [abs(model_yield(T) - y) for T, y in zip(mats, yields_by_mat)]
    return float(np.mean(errs))


def markov_switching(rets, k_regimes=2):
    from statsmodels.tsa.regime_switching.markov_autoregression import MarkovAutoregression

    r = pd.Series(rets).dropna()
    res = MarkovAutoregression(r, k_regimes=k_regimes, order=1, switching_variance=True).fit(disp=False)
    probs = res.smoothed_marginal_probabilities  # DataFrame property in this statsmodels version
    return {"regime_means": [float(res.params.get(f"const[{i}]", np.nan)) for i in range(k_regimes)],
            "regime_vols": [float(np.sqrt(res.params.get(f"sigma2[{i}]", np.nan))) for i in range(k_regimes)],
            "params": {k: float(v) for k, v in res.params.items() if "switching" not in k}}


def egarch_vs_garch(rets):
    r = pd.Series(rets).dropna() * 100
    out = {}
    for name, spec in [("GARCH", dict(vol="Garch", p=1, q=1)),
                       ("EGARCH", dict(vol="EGARCH", p=1, q=1))]:
        res = arch_model(r, mean="Constant", **spec).fit(disp="off")
        out[name] = {"aic": float(res.aic), "bic": float(res.bic)}
    return out


def nn_vs_linear_forecast(rets, n_lags=5):
    """Problem 12.2 style: AR(5) linear vs MLP on lagged returns, in/out RMSE."""
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler

    r = pd.Series(rets).dropna()
    X = pd.DataFrame({f"lag{i}": r.shift(i) for i in range(1, n_lags + 1)})
    y = r.rename("y")
    df = pd.concat([X, y], axis=1).dropna()
    split = int(0.7 * len(df))
    tr, te = df.iloc[:split], df.iloc[split:]
    lin = LinearRegression().fit(tr.drop(columns=["y"]), tr["y"])
    rmse_lin_out = float(np.sqrt(np.mean((te["y"] - lin.predict(te.drop(columns=["y"]))) ** 2)))
    sc = StandardScaler().fit(tr.drop(columns=["y"]))
    mlp = MLPRegressor(hidden_layer_sizes=(10,), max_iter=500, random_state=0)
    mlp.fit(sc.transform(tr.drop(columns=["y"])), tr["y"])
    rmse_mlp_out = float(np.sqrt(np.mean((te["y"] - mlp.predict(sc.transform(te.drop(columns=["y"])))) ** 2)))
    rmse_lin_in = float(np.sqrt(np.mean((tr["y"] - lin.predict(tr.drop(columns=["y"]))) ** 2)))
    rmse_mlp_in = float(np.sqrt(np.mean((tr["y"] - mlp.predict(sc.transform(tr.drop(columns=["y"])))) ** 2)))
    return {"lin_in": rmse_lin_in, "lin_out": rmse_lin_out, "mlp_in": rmse_mlp_in, "mlp_out": rmse_mlp_out}


def kernel_beta(x, y):
    """Problem 12.3 style: kernel-ridge (RBF) conditional beta vs OLS beta."""
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.linear_model import LinearRegression

    x = np.asarray(x, dtype=float).reshape(-1, 1); y = np.asarray(y, dtype=float)
    ols = LinearRegression().fit(x, y)
    kr = KernelRidge(kernel="rbf", alpha=1.0, gamma=1.0).fit(x, y)
    grid = np.quantile(x, [0.1, 0.5, 0.9]).reshape(-1, 1)
    # local slope of kernel fit at grid points (finite diff)
    h = 1e-4
    slopes = [(float(np.asarray(kr.predict(np.atleast_2d(g + h))).ravel()[0]) - float(np.asarray(kr.predict(np.atleast_2d(g - h))).ravel()[0])) / (2 * h) for g in grid]
    return {"ols_beta": float(ols.coef_[0]), "kernel_slopes_q10_q50_q90": [float(s) for s in slopes]}
