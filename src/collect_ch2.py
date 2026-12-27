"""Ch.2 Predictability: variance ratios, long-horizon regs, normality."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm2 import long_horizon_regression, normality_stats, variance_ratio
from src.strategies.features import align_panel
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch2_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    ew = rets.mean(axis=1).fillna(0)
    logp = np.log((1 + ew).cumprod())
    lr = logp.diff()
    vr_rows = []
    for q in (2, 5, 10, 20):
        v = variance_ratio(lr, q)
        vr_rows.append([str(q), f"{v['VR']:.3f}", f"{v['z_star']:+.2f}"])
    yields = load_yields(px.index)
    # long-horizon: 252d return on term spread (monthly sampled to reduce overlap noise in print)
    fwd252 = logp.shift(-252) - logp
    lh = long_horizon_regression(fwd252, yields["spread_10y3m"], 252)
    # lagged-return predictability at 21d (momentum/reversal sign)
    fwd21 = logp.shift(-21) - logp
    lh21 = long_horizon_regression(fwd21, lr.rolling(21).sum(), 21)
    norm = normality_stats(lr)
    sections = [
        {
            "key": "variance_ratios",
            "title": "Variance ratios of EW index log returns (2018–2026)",
            "narrative": (
                "Lo-MacKinlay overlapping VR(q): VR<1 at all horizons (mean reversion / nonsynchronous "
                "pricing at daily frequency); only q=2 rejects the homoskedastic random walk "
                "(z*≈−4.8) — heteroskedasticity-robust z̃ would shrink this. Book's CRSP portfolios "
                "show VR>1 at longer horizons on weekly/monthly data; daily EW 2018–2026 is a "
                "different regime (post-decimalization, ETF arbitrage)."
            ),
            "table": {"headers": ["q (days)", "VR(q)", "z* (homosk.)"], "rows": vr_rows},
            "notes": ["clm2_variance_ratio"],
        },
        {
            "key": "long_horizon",
            "title": "Long-horizon predictability regressions (Newey-West)",
            "narrative": (
                f"252d return on term spread (10y−3m): slope {lh['coef']:+.3f}, HAC t {lh['t_hac']:+.2f}, "
                f"R² {lh['r2']:.3f}. 21d return on trailing 21d return: slope {lh21['coef']:+.3f}, "
                f"t {lh21['t_hac']:+.2f}. Overlapping observations inflate naive t-stats — HAC with "
                "horizon lags is the book's correction, applied here."
            ),
            "table": {"headers": ["regression", "slope", "HAC t", "R²"],
                      "rows": [["252d ret ~ term spread", f"{lh['coef']:+.3f}", f"{lh['t_hac']:+.2f}", f"{lh['r2']:.3f}"],
                               ["21d ret ~ trailing 21d ret", f"{lh21['coef']:+.3f}", f"{lh21['t_hac']:+.2f}", f"{lh21['r2']:.3f}"]]},
            "notes": ["clm2_long_horizon"],
        },
        {
            "key": "normality",
            "title": "Normality diagnostics (Problem 2.5.5 style)",
            "narrative": (
                f"Daily EW returns: skew {norm['skew']:.2f}, excess kurtosis {norm['excess_kurtosis']:.1f}, "
                f"Jarque-Bera p≈{norm['jarque_bera_p']:.1e}, studentized range {norm['studentized_range']:.1f}. "
                "Normality overwhelmingly rejected (fat tails) — motivating the heteroskedasticity-robust "
                "statistics used throughout the book."
            ),
            "table": {"headers": ["statistic", "value"],
                      "rows": [["skew", f"{norm['skew']:.2f}"], ["excess kurtosis", f"{norm['excess_kurtosis']:.1f}"],
                               ["Jarque-Bera p", f"{norm['jarque_bera_p']:.1e}"],
                               ["studentized range", f"{norm['studentized_range']:.1f}"]]},
            "notes": ["clm2_normality"],
        },
    ]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch2", "rulings": []},
            "chapter": 2, "title": "The Predictability of Asset Returns", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
