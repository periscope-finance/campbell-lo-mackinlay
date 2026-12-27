"""Ch.9 Derivative pricing (Problem 9.4 style): BS vs MC + delta-hedge error.

Calibrate GBM (mu, sigma) to the underlying's daily returns; price ATM call
by Monte Carlo (book Problem 9.4.1-9.4.2 asks MC price + 95% CI + sims for
$0.05 accuracy) and by Black-Scholes; simulate discrete delta hedging and
report hedging-error distribution. Goldman-Sosin-Gatto comparison from
Problem 9.4.3 is NOT transcribed (formula not in extractable text) — flagged.
"""

import numpy as np
import pandas as pd
from scipy.stats import norm


def bs_call(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return float(S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2))


def delta_hedge_sim(S0, K, T, r, sigma, n_paths=2000, steps=250, seed=0):
    """Short call, daily delta hedge. Returns price MC, BS price, hedge P&L stats."""
    rng = np.random.default_rng(seed)
    dt = T / steps
    z = rng.normal(size=(n_paths, steps))
    S = S0 * np.exp(np.cumsum((r - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z, axis=1))
    S_full = np.column_stack([np.full(n_paths, S0), S])
    bs = bs_call(S0, K, T, r, sigma)
    mc_price = float(np.exp(-r * T) * np.mean(np.maximum(S_full[:, -1] - K, 0)))
    mc_se = float(np.exp(-r * T) * np.std(np.maximum(S_full[:, -1] - K, 0)) / np.sqrt(n_paths))
    # delta hedge: short 1 call, hedge with delta shares rebalanced daily, finance at r
    def delta(Sv, tau):
        if tau <= 0:
            return (Sv > K).astype(float)
        d1 = (np.log(np.maximum(Sv, 1e-9) / K) + (r + 0.5 * sigma**2) * tau) / (sigma * np.sqrt(tau))
        return norm.cdf(d1)

    cash = np.full(n_paths, bs)  # premium received, invested
    shares = np.zeros(n_paths)
    for t in range(steps):
        tau = T - t * dt
        d = delta(S_full[:, t], tau)
        trade = d - shares
        cash = cash * np.exp(r * dt) - trade * S_full[:, t]
        shares = d
    payoff = np.maximum(S_full[:, -1] - K, 0)
    pnl = cash + shares * S_full[:, -1] - payoff  # terminal hedge P&L (discounted terms approx)
    pnl_disc = pnl * np.exp(-r * 0)  # cash already accumulated at r
    return {"bs_price": bs, "mc_price": mc_price, "mc_se": mc_se,
            "hedge_pnl_mean": float(pnl_disc.mean()), "hedge_pnl_std": float(pnl_disc.std()),
            "n_paths": n_paths}
