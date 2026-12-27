import unittest

import numpy as np
import pandas as pd

from src.registry import BY_ID, by_chapter
from src.strategies.clm101112 import fit_vasicek_ou, kernel_beta
from src.strategies.clm2 import normality_stats, variance_ratio
from src.strategies.clm34 import event_study, roll_spreads
from src.strategies.clm5 import grs_test


class TestRegistry(unittest.TestCase):
    def test_all_chapters_mapped(self):
        for ch in range(1, 13):
            self.assertTrue(by_chapter(ch), f"ch{ch} unmapped")
        self.assertEqual(len(BY_ID), 19)


class TestVR(unittest.TestCase):
    def test_iid_vr_near_one(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.normal(0, 0.01, 5000))
        v = variance_ratio(r, 5)
        self.assertAlmostEqual(v["VR"], 1.0, delta=0.08)

    def test_normality_fat_tails(self):
        rng = np.random.default_rng(0)
        r = pd.Series(rng.standard_t(3, 5000) * 0.01)
        s = normality_stats(r)
        self.assertLess(s["jarque_bera_p"], 0.01)


class TestGRS(unittest.TestCase):
    def test_strong_alpha_rejects(self):
        N, T, K = 10, 500, 1
        F, p = grs_test(np.full(N, 0.002), np.eye(N) * 0.0004,
                        np.array([0.0004]), np.array([[0.0001]]), T, N, K)
        self.assertGreater(F, 2.0)
        self.assertLess(p, 0.01)

    def test_zero_alpha_not_rejected(self):
        N, T, K = 10, 500, 1
        F, p = grs_test(np.zeros(N), np.eye(N) * 0.0004,
                        np.array([0.0004]), np.array([[0.0001]]), T, N, K)
        self.assertAlmostEqual(F, 0.0, places=9)


class TestMicroEvent(unittest.TestCase):
    def test_roll_spread_nonnegative(self):
        rng = np.random.default_rng(1)
        idx = pd.bdate_range("2020-01-01", periods=300)
        rets = pd.DataFrame(rng.normal(0, 0.01, (300, 3)), index=idx, columns=list("ABC"))
        s = roll_spreads(rets)
        self.assertTrue((s >= 0).all())

    def test_event_study_zero(self):
        rng = np.random.default_rng(2)
        idx = pd.bdate_range("2020-01-01", periods=400)
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 2)), axis=0)),
                          index=idx, columns=["A", "B"])
        rets = px.pct_change()
        ev = pd.DataFrame({"ticker": ["A"] * 20,
                           "date": idx[rng.integers(150, 350, 20)]})
        r = event_study(px, rets, rets.mean(axis=1).fillna(0), ev)
        self.assertEqual(r["n_events"], 20)


class TestCLM12(unittest.TestCase):
    def test_kernel_beta_linear(self):
        rng = np.random.default_rng(3)
        x = rng.normal(0, 1, 500)
        y = 1.5 * x + rng.normal(0, 0.1, 500)
        kb = kernel_beta(x, y)
        self.assertAlmostEqual(kb["ols_beta"], 1.5, delta=0.1)

    def test_vasicek_bounds(self):
        rng = np.random.default_rng(4)
        y = pd.Series(np.abs(rng.normal(0.03, 0.005, 1000)))
        fit = fit_vasicek_ou(y)
        self.assertTrue(0.05 <= fit["kappa"] <= 5.0)
        self.assertTrue(0.0 <= fit["theta"] <= 0.12)


if __name__ == "__main__":
    unittest.main()
