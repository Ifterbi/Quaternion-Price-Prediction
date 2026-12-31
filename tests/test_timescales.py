"""
Offline tests for the comparison of time scales.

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

import anomaly_oscillator as ao
import momentum_sizing as ms
import timescales as ts
from test_momentum_sizing import example


class Versions(unittest.TestCase):
    def test_the_apps_version_is_the_apps_signal(self):
        candles, unusual = example(1500)
        ours = ts.all_versions(candles, unusual)
        self.assertEqual(ours.shape[1], 20)
        np.testing.assert_array_equal(ours[ts.APP], ao.trade(ms.signals(candles, unusual)["sized"].to_numpy()))

    def test_later_days_change_nothing_earlier(self):
        candles, unusual = example(1500)
        for cut in (1200, 1203):  # In different parts of a week.
            later, other = candles.copy(), unusual.copy()
            later.iloc[cut:] = later.iloc[cut:].to_numpy()[::-1] * 3
            other.iloc[cut:] = 0.99
            whole = ts.all_versions(candles, unusual).iloc[:cut]
            pd.testing.assert_frame_equal(whole, ts.all_versions(later, other).iloc[:cut])
            pd.testing.assert_frame_equal(whole, ts.all_versions(candles[:cut], unusual[:cut]))

    def test_weeks_end_on_their_last_trading_day(self):
        candles, unusual = example(100)
        close, _ = ts.weekly(candles, unusual)
        self.assertEqual(set(close.index.dayofweek), {6})
        weekdays = candles[candles.index.dayofweek < 5]
        weekdays = weekdays.drop(weekdays.index[weekdays.index.dayofweek == 4][3])  # A holiday on a Friday.
        close, _ = ts.weekly(weekdays, unusual)
        self.assertEqual((close.index.dayofweek == 3).sum(), 1)


class Verdict(unittest.TestCase):
    def made_up(self, better, seed=0, days=2500):
        """20 versions; *better* is the extra daily return of holding when the short one buys."""
        rng, index = np.random.default_rng(seed), pd.date_range("2019-01-01", periods=days)
        names = [ts.APP, *(f"v{i}" for i in range(19))]
        held = pd.DataFrame({v: np.repeat(rng.integers(0, 2, days // 10 + 1), 10)[:days] for v in names}, index=index)
        move = pd.Series(rng.normal(0, 0.02, days) + better * (held["v3"] - 0.5), index=index)
        return ts.compare({"A": held.astype(float)}, {"A": move})

    def test_a_better_scale_is_found_and_luck_is_not(self):
        found = self.made_up(0.01)
        self.assertEqual((found["better"], found["real"]), (["v3"], ["v3"]))
        nothing = [self.made_up(0.0, seed) for seed in range(1, 21)]
        self.assertLessEqual(sum(bool(r["better"]) for r in nothing), 4)
        self.assertLessEqual(sum(bool(r["real"]) for r in nothing), 4)


if __name__ == "__main__":
    unittest.main()
