"""Ch.11 Term-structure models: Vasicek MLE on DGS3MO + curve RMSE."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm101112 import fit_vasicek_ou, vasicek_curve_rmse
from src.strategies.features import align_panel
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch11_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    fit = fit_vasicek_ou(yields["DGS3MO"] / 100)
    last = yields.iloc[-1]
    mats = [0.25, 2.0, 5.0, 10.0]
    obs = [last["DGS3MO"] / 100, last["DGS2"] / 100, last["DGS5"] / 100, last["DGS10"] / 100]
    rmse = vasicek_curve_rmse(obs, mats, fit["kappa"], fit["theta"], fit["eps"], float(obs[0]))
    sections = [{
        "key": "vasicek_fit",
        "title": "Vasicek OU fit to 3-month rate (FRED DGS3MO, daily)",
        "narrative": (
            f"Gaussian OU/Vasicek MLE (bounded): kappa={fit['kappa']:.2f} (half-life {fit['half_life_years']:.1f}y), "
            f"theta={fit['theta']:.2%}, eps={fit['eps']:.2%}. Unbounded MLE degenerates toward a random "
            "walk (kappa->0, theta->far tail) on this 8y window — mean reversion is weakly identified. "
            f"One-factor affine curve fit to the latest "
            f"observed curve (0.25/2/5/10y): mean abs error {rmse:.2%} — a single factor cannot "
            "match a curved term structure, the book's motivation for multifactor affine models (Ch.11)."
        ),
        "table": {"headers": ["parameter", "value"],
                  "rows": [["kappa", f"{fit['kappa']:.2f}"], ["theta (long-run)", f"{fit['theta']:.2%}"],
                           ["eps (vol)", f"{fit['eps']:.2%}"], ["half-life (years)", f"{fit['half_life_years']:.1f}"],
                           ["curve MAE", f"{rmse:.2%}"]]},
        "notes": ["clm11_vasicek_fit"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch11", "rulings": []},
            "chapter": 11, "title": "Term-Structure Models", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
