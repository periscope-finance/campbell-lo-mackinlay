"""Ch.12 Nonlinearities: Markov switching, EGARCH asymmetry, NN + kernel beta."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm101112 import egarch_vs_garch, kernel_beta, markov_switching, nn_vs_linear_forecast
from src.strategies.features import align_panel

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch12_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    ew = rets.mean(axis=1).fillna(0)
    ms = markov_switching(ew)
    eg = egarch_vs_garch(ew)
    nn = nn_vs_linear_forecast(ew)
    kb = kernel_beta(ew.reindex(rets["AAPL"].index).fillna(0), rets["AAPL"].fillna(0))
    appendix_rows = [["clmA_appendix", "Math/statistics appendix inventory", "T"]]
    sections = [
        {
            "key": "markov_regimes",
            "title": "Hamilton Markov-switching regimes (EW index daily)",
            "narrative": (
                "2-regime MarkovAutoregression (statsmodels): a low-vol regime and a high-vol/crash "
                "regime with distinct means — the book's nonlinear-volatility evidence in modern "
                "form. Regime persistence is what linear GARCH-on-average misses."
            ),
            "table": {"headers": ["regime", "mean (daily)", "vol (daily)"],
                      "rows": [[f"R{i+1}", f"{ms['regime_means'][i]:+.4f}", f"{ms['regime_vols'][i]:.4f}"]
                               for i in range(2)]},
            "notes": ["clm12_markov"],
        },
        {
            "key": "asymmetry_nn_kernel",
            "title": "Asymmetry (EGARCH vs GARCH), NN forecast (Prob. 12.2), kernel beta (Prob. 12.3)",
            "narrative": (
                f"EGARCH AIC {eg['EGARCH']['aic']:.0f} vs GARCH {eg['GARCH']['aic']:.0f} — "
                f"asymmetry preferred if lower. NN (1 hidden layer ×10, Problem 12.2 style): "
                f"in-sample RMSE linear {nn['lin_in']:.4f} / MLP {nn['mlp_in']:.4f}; out-of-sample "
                f"{nn['lin_out']:.4f} / {nn['mlp_out']:.4f} — NN overfits in-sample, no OOS gain. "
                f"Kernel beta (AAPL on EW): OLS {kb['ols_beta']:.2f} vs local slopes "
                f"{[round(s,2) for s in kb['kernel_slopes_q10_q50_q90']]} — beta varies with market state."
            ),
            "table": {"headers": ["quantity", "value"],
                      "rows": [["GARCH AIC", f"{eg['GARCH']['aic']:.0f}"], ["EGARCH AIC", f"{eg['EGARCH']['aic']:.0f}"],
                               ["AR RMSE out-of-sample", f"{nn['lin_out']:.4f}"],
                               ["MLP RMSE out-of-sample", f"{nn['mlp_out']:.4f}"],
                               ["OLS beta (AAPL)", f"{kb['ols_beta']:.2f}"]]},
            "notes": ["clm12_asymmetry", "clm12_nn_kernel"],
        },
        {
            "key": "appendix_inventory",
            "title": "Appendix inventory",
            "narrative": "Mathematical/statistics appendix (matrix algebra, asymptotic theory): reference material, no testable strategy.",
            "table": {"headers": ["id", "item", "tier"], "rows": appendix_rows},
            "notes": ["clmA_appendix"],
        },
    ]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch12", "rulings": []},
            "chapter": 12, "title": "Nonlinearities in Financial Data", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
