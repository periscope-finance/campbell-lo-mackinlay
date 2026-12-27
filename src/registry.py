"""Tier registry mirroring STRATEGIES.md: id -> (chapter, name, tier)."""

BY_ID = {
    "clm1_intro": (1, "Joint-hypothesis framing", "T"),
    "clm2_variance_ratio": (2, "Lo-MacKinlay variance ratio test", "A"),
    "clm2_long_horizon": (2, "Long-horizon predictability regressions (HAC)", "A"),
    "clm2_normality": (2, "Skew/kurtosis/studentized range", "A"),
    "clm3_roll_spread": (3, "Roll (1984) implied bid-ask spread", "B"),
    "clm3_nonsync": (3, "Nonsynchronous-trading lead-lag correlations", "A"),
    "clm4_event_study": (4, "Market-model CAR around earnings", "A"),
    "clm5_capm": (5, "CAPM time-series regressions + GRS test", "A"),
    "clm5_beta_stability": (5, "Beta stability across subsamples", "A"),
    "clm6_multifactor": (6, "Observable-factor regressions + GRS", "A"),
    "clm7_present_value": (7, "Campbell-Shiller variance decomposition", "B"),
    "clm8_icapm": (8, "Two-pass multifactor (macro factors) pricing", "B"),
    "clm9_bs_hedge": (9, "Black-Scholes + MC delta-hedge error", "A"),
    "clm10_expectations": (10, "Expectations theory forward-spot regressions", "A"),
    "clm11_vasicek_fit": (11, "Vasicek fit to short rate + curve RMSE", "A"),
    "clm12_markov": (12, "Hamilton Markov-switching regimes", "A"),
    "clm12_nn_kernel": (12, "NN forecast + kernel beta", "A"),
    "clm12_asymmetry": (12, "Return-volatility asymmetry (EGARCH vs GARCH)", "A"),
    "clmA_appendix": (12, "Math/statistics appendix inventory", "T"),
}


def by_chapter(n):
    return [(sid, ch, name, tier) for sid, (ch, name, tier) in BY_ID.items() if ch == n]
