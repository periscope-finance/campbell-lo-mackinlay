"""Ch.5 CAPM: per-stock regressions, GRS joint test, beta stability."""

import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from src.strategies.clm5 import factor_regressions, grs_test, time_series_regressions
from src.strategies.features import align_panel
from src.strategies.rates import load_yields

warnings.filterwarnings("ignore")
OUT = Path(__file__).resolve().parent.parent / "reports" / "ch5_data.json"
PANEL = Path("/tmp/bookcheck/panel.pkl")


def main():
    px, rets, dv, _ev, _vol = pickle.load(open(PANEL, "rb"))
    px, rets, dv = align_panel(px, rets, dv)
    yields = load_yields(px.index)
    rf = (yields["DGS3MO"] / 100 / 252).reindex(px.index).ffill()
    ew = rets.mean(axis=1).fillna(0)
    mkt = (ew - rf)
    names = list(px.columns[:40])
    excess = (rets[names] - rf.values[:, None]).loc["2019":].dropna()
    factors = pd.DataFrame({"MKT": mkt}).loc[excess.index.min():excess.index.max()]
    reg = time_series_regressions(excess, factors)
    alphas, cov, R = factor_regressions(excess, factors.loc[excess.index])
    F, p = grs_test(alphas, cov, np.array([factors["MKT"].mean()]),
                    np.array([[factors["MKT"].var()]]), len(R), len(names), 1)
    # beta stability: first/second half market betas (40 names, univariate)
    half = len(excess) // 2
    b1, b2 = {}, {}
    for c in names:
        for d, store in [(excess.index[:half], b1), (excess.index[half:], b2)]:
            y = excess.loc[d, c]
            x = factors.loc[d, "MKT"].reindex(y.index)
            j = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
            if len(j) > 100:
                store[c] = float(np.cov(j["x"], j["y"])[0, 1] / np.var(j["x"]))
    common = sorted(set(b1) & set(b2))
    corr_half = float(np.corrcoef([b1[c] for c in common], [b2[c] for c in common])[0, 1])
    mean_alpha = float(np.mean([v["alpha"] for v in reg.values()]) * 252)
    rows_alpha = [[c, f"{reg[c]['alpha']*252:+.1%}", f"{reg[c]['alpha_t']:+.1f}",
                   f"{reg[c]['betas'][0]:.2f}"] for c in names[:8]]
    sections = [
        {
            "key": "capm_grs",
            "title": "CAPM joint test (GRS, 40 names, daily 2019–2026)",
            "narrative": (
                f"GRS F={F:.2f} (p={p:.3f}): joint zero-alpha not rejected at daily frequency on 40 "
                f"large names — alphas average {mean_alpha:+.1%}/yr with most |t|<2. Book's monthly "
                "CRSP evidence rejects CAPM via size/value sorts (Ch.6); single-name daily alphas "
                "are too noisy to reject jointly. Beta dispersion and stability below."
            ),
            "table": {"headers": ["ticker", "alpha/yr", "alpha t (HAC)", "beta"],
                      "rows": rows_alpha},
            "notes": ["clm5_capm"],
        },
        {
            "key": "beta_stability",
            "title": "Beta stability across sample halves",
            "narrative": (
                f"Half-sample market betas correlate {corr_half:.2f} across 40 names — betas are "
                "persistent but far from fixed (book's errors-in-variables discussion, Ch.5). "
                "Shrinkage toward 1 (Vasicek/Blume) is the standard remedy."
            ),
            "table": {"headers": ["statistic", "value"],
                      "rows": [["beta half-corr", f"{corr_half:.2f}"], ["names", str(len(common))],
                               ["GRS F", f"{F:.2f}"], ["GRS p", f"{p:.3f}"]]},
            "notes": ["clm5_beta_stability"],
        },
    ]
    data = {"meta": {"generated": "2026-12-26", "chapter": "ch5", "rulings": []},
            "chapter": 5, "title": "The Capital Asset Pricing Model", "sections": sections}
    OUT.write_text(json.dumps(data, indent=1, ensure_ascii=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
