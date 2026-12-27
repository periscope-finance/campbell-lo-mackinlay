"""Ch.10 Fixed income: expectations-hypothesis forward-spread regression (FRED)."""

import json
import pickle
import warnings
from pathlib import Path

from src.strategies.clm101112 import expectations_regression
from src.strategies.features import align_panel
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch10_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    res = expectations_regression(yields["DGS10"], yields["DGS3MO"])
    sections = [{
        "key": "expectations_hypothesis",
        "title": "Expectations theory: excess returns on forward-spot spread (monthly)",
        "narrative": (
            f"Fama-Bliss style regression on FRED monthly data 2018–2026: slope "
            f"{res['coef_on_spread']:+.2f} (HAC t {res['t']:+.2f}, R² {res['r2']:.3f}, n={res['n']}). "
            "Expectations hypothesis (pure) predicts slope 1; ours is insignificantly different "
            "from zero and far from 1 — at monthly frequency over 2018–2026 (one hiking cycle) the "
            "test has no power either way. Book's 1964–85 evidence rejects the pure form via "
            "time-varying premia; our window is too short/cyclical to replicate that rejection."
        ),
        "table": {"headers": ["quantity", "value"],
                  "rows": [["slope on spread", f"{res['coef_on_spread']:+.2f}"],
                           ["HAC t", f"{res['t']:+.2f}"], ["R²", f"{res['r2']:.3f}"], ["n months", str(res["n"])]]},
        "notes": ["clm10_expectations"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch10", "rulings": []},
            "chapter": 10, "title": "Fixed-Income Securities", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
