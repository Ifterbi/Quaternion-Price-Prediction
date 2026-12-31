"""
Offline tests for the likely range corrected with the anomaly score.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import anomaly_range as ar
import risk_plan as rp
from test_risk_plan import random_candles


def candles_after(unusual, seed, strength):
    """Days whose size depends on how unusual the day before was."""
    n, rng = len(unusual), np.random.default_rng(seed)
    size = 0.02 * (1 + strength * np.r_[0, unusual[:-1]] ** 4)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, n) * size))
    before = np.r_[100, close[:-1]]
    wick = lambda: 1 + np.abs(rng.normal(0, 0.5, n)) * size
    return pd.DataFrame({
        "Open": before, "High": np.maximum(before, close) * wick(), "Low": np.minimum(before, close) / wick(),
        "Close": close, "Volume": 1.0}, index=pd.date_range("2015-01-01", periods=n))


class Correction(unittest.TestCase):
    def test_without_a_score_it_is_the_range_of_the_app(self):
        candles = random_candles(1500)
        for days in (1, 7):
            pd.testing.assert_frame_equal(ar.score_days(candles, days, None), rp.range_score(candles, days, True))

    def test_later_days_change_nothing_earlier(self):
        candles = random_candles(1500)
        unusual = pd.Series(np.random.default_rng(0).random(1500), index=candles.index)
        later, other = candles.copy(), unusual.copy()
        later.iloc[1200:] = later.iloc[1200:].to_numpy()[::-1] * 3
        other.iloc[1200:] = 0.99
        for days in (1, 7):
            a, b = ar.score_days(candles, days, unusual), ar.score_days(later, days, other)
            # The outcome of the last days before the change is itself changed.
            pd.testing.assert_frame_equal(a.iloc[:1200 - days], b.iloc[:1200 - days])
            self.assertGreater(a.iloc[:1200 - days]["score"].notna().sum(), 300)

    def test_learns_the_line_and_waits_until_outcomes_are_known(self):
        unusual = pd.Series(np.random.default_rng(1).random(900))
        out = ar.correction(1 + unusual, unusual, 7)
        self.assertTrue((out[:ar.MIN_HISTORY + 6] == 1).all())
        np.testing.assert_allclose(out[600:], (1 + unusual[600:]) / 1.5, rtol=0.05)


class Verdict(unittest.TestCase):
    def verdict(self, strength):
        results = {}
        for i, ticker in enumerate("ABCD"):
            unusual = np.random.default_rng(i).random(2500)
            candles = candles_after(unusual, 10 + i, strength)
            results[ticker] = ar.compare(candles, pd.Series(unusual, index=candles.index), 1)
        return ar.judge(results, {"one": ["A", "B"], "two": ["C", "D"]}, 3)

    def test_a_useful_score_passes_and_a_useless_one_does_not(self):
        useful, useless = self.verdict(2.0), self.verdict(0.0)
        self.assertTrue(useful["score_helps"] and useful["autoencoder_needed"])
        self.assertFalse(useful["simple_helps"] or useless["score_helps"] or useless["autoencoder_needed"])


if __name__ == "__main__":
    unittest.main()
