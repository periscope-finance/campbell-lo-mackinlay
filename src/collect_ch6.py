"""Ch.6 Multifactor: observable sort factors + GRS vs CAPM-only."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm5 import factor_regressions, grs_test, sort_spread_factor
from src.strategies.features import align_panel, build_features
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch6_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    rf = (yields["DGS3MO"] / 100 / 252).reindex(px.index).ffill()
    ew = rets.mean(axis=1).fillna(0)
    feats = build_features(px, rets, dv)
    names = list(px.columns[:100])
    excess = (rets[names] - rf.values[:, None]).loc["2019":].dropna()
    rets100 = rets[names]
    mom_f = sort_spread_factor(feats["mom252_21"][names], rets100)
    vol_f = sort_spread_factor(feats["vol21"][names], rets100)
    liq_f = sort_spread_factor(feats["logdollarvol21"][names], rets100)
    factors = pd.DataFrame({"MKT": (ew - rf), "MOM": mom_f, "VOL": vol_f, "LIQ": liq_f})
    factors = factors.loc[excess.index.min():excess.index.max()].dropna()
    excess = excess.loc[factors.index]
    # multifactor GRS
    alphas, cov, R = factor_regressions(excess, factors)
    Fm, pm = grs_test(alphas, cov, factors.mean().to_numpy(), factors.cov().to_numpy(),
                      len(R), len(names), factors.shape[1])
    # CAPM-only GRS on same names/window
    fcapm = factors[["MKT"]]
    a1, c1, R1 = factor_regressions(excess, fcapm)
    Fc, pc = grs_test(a1, c1, np.array([factors["MKT"].mean()]),
                      np.array([[factors["MKT"].var()]]), len(R1), len(names), 1)
    # avg |alpha| shrink
    shrink = float(np.mean(np.abs(alphas)) / np.mean(np.abs(a1)))
    sections = [{
        "key": "multifactor_grs",
        "title": "CAPM vs multifactor joint alpha tests (100 names)",
        "narrative": (
            f"Observable factors (book Ch.6): market + momentum/vol/liquidity sort spreads "
            f"(estate proxies for SMB/HML — flagged, no fundamentals sorts). GRS: CAPM-only "
            f"F={Fc:.2f} (p={pc:.3f}) vs multifactor F={Fm:.2f} (p={pm:.3f}); mean |alpha| shrinks "
            f"by factor {shrink:.2f}. Additional factors help but do not fully zero the alphas on "
            "price-sorted factors — the book's Fama-French evidence needs book-to-market sorts."
        ),
        "table": {"headers": ["model", "GRS F", "p-value", "mean |alpha|/yr"],
                  "rows": [["CAPM (MKT)", f"{Fc:.2f}", f"{pc:.3f}", f"{np.mean(np.abs(a1))*252:.1%}"],
                           ["Multifactor (4)", f"{Fm:.2f}", f"{pm:.3f}", f"{np.mean(np.abs(alphas))*252:.1%}"]]},
        "notes": ["clm6_multifactor"],
    }]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch6", "rulings": []},
            "chapter": 6, "title": "Multifactor Pricing Models", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
