"""Ch.9 Derivatives (Problem 9.4 style): AAPL-calibrated MC price + hedge error."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np

from src.strategies.clm9 import delta_hedge_sim
from src.strategies.features import align_panel
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch9_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    r = float(yields["DGS3MO"].iloc[-1] / 100)
    S0 = float(px["AAPL"].dropna().iloc[-1])
    res = delta_hedge_sim(S0, S0, 1.0, r, float(rets["AAPL"].std() * np.sqrt(252)))
    # sims needed for $0.05 accuracy: n = (1.96*std_payoff_disc/0.05)^2 approx from MC se at 2000
    n_needed = int((res["mc_se"] * np.sqrt(res["n_paths"]) * 1.96 / 0.05) ** 2)
    sections = [{
        "key": "bs_mc_hedge",
        "title": "ATM 1y call: Black-Scholes vs Monte Carlo + delta-hedge error",
        "narrative": (
            f"AAPL spot {S0:.0f}, sigma from 2018–2026 daily returns, r=DGS3MO. BS {res['bs_price']:.2f} "
            f"vs MC {res['mc_price']:.2f} ± {res['mc_se']:.2f} (Problem 9.4.2: ~{n_needed:,} sims for "
            "±$0.05 at 95%). Daily delta hedging of a short call: terminal P&L mean "
            f"{res['hedge_pnl_mean']:+.2f}, std {res['hedge_pnl_std']:.2f} — discrete hedging "
            "error is the price of the replication insight (continuous rebalancing would zero it)."
        ),
        "table": {"headers": ["quantity", "value"],
                  "rows": [["BS price", f"{res['bs_price']:.2f}"], ["MC price", f"{res['mc_price']:.2f}"],
                           ["MC std err", f"{res['mc_se']:.2f}"], ["sims for ±0.05 (95%)", f"{n_needed:,}"],
                           ["hedge P&L std", f"{res['hedge_pnl_std']:.2f}"]]},
        "notes": ["clm9_bs_hedge"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch9", "rulings": []},
            "chapter": 9, "title": "Derivative Pricing Models", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
