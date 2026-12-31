"""
Offline tests for momentum sized by the anomaly score.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import momentum_sizing as ms
from test_anomaly_range import candles_after


def example(days=2500, strength=2.0, seed=0):
    unusual = np.random.default_rng(seed).random(days)
    candles = candles_after(unusual, 10 + seed, strength)
    return candles, pd.Series(unusual, index=candles.index)


class Direction(unittest.TestCase):
    def test_follows_the_trend(self):
        candles, _ = example(800)
        for drift in (0.03, -0.03):
            trending = candles.assign(Close=candles["Close"] * np.exp(drift * np.arange(800)))
            self.assertGreater(ms.momentum(trending).iloc[-1] * np.sign(drift), 0.7)
        self.assertTrue(ms.momentum(candles).dropna().between(-1, 1).all())


class Size(unittest.TestCase):
    def test_larger_moves_are_expected_after_days_that_bring_them(self):
        candles, unusual = example()
        s = ms.signals(candles, unusual).iloc[1000:]
        self.assertGreater(s["size"][unusual > 0.95].mean(), s["size"][unusual < 0.5].mean() * 1.1)
        # The size never changes the direction.
        np.testing.assert_array_equal(np.sign(s["sized"]), np.sign(s["direction"]))
        louder = s["size"] > 1
        self.assertTrue((s["sized"].abs() >= s["momentum"].abs())[louder].all())
        self.assertTrue((s["careful"].abs() <= s["momentum"].abs())[louder].all())

    def test_expected_moves_match_what_followed(self):
        candles, unusual = example()
        log = np.log(candles["Close"])
        actual = (log.shift(-5) - log).abs() * 100
        move = ms.expected_size(candles, unusual)["move"]
        self.assertAlmostEqual((move / actual.mean()).iloc[1000:].mean(), 1, delta=0.15)

    def test_a_useful_score_is_told_from_a_useless_one(self):
        def gap(strength):
            frames = []
            for seed in range(3):
                candles, unusual = example(strength=strength, seed=seed)
                log = np.log(candles["Close"])
                frames.append(ms.signals(candles, unusual).assign(
                    ticker=seed, actual=(log.shift(-5) - log).abs() * 100, date=candles.index))
            return ms.test_sizes(pd.concat(frames, ignore_index=True))["gap"]
        self.assertLess(gap(4.0)[1], 0)
        self.assertGreater(gap(0.0)[1], 0)


class Causal(unittest.TestCase):
    def test_later_days_change_nothing_earlier(self):
        candles, unusual = example(1500)
        later, other = candles.copy(), unusual.copy()
        later.iloc[1200:] = later.iloc[1200:].to_numpy()[::-1] * 3
        other.iloc[1200:] = 0.99
        a, b = ms.signals(candles, unusual), ms.signals(later, other)
        pd.testing.assert_frame_equal(a.iloc[:1200], b.iloc[:1200])
        self.assertTrue(np.isfinite(a.iloc[1199]).all())

    def test_live_signals_start_when_a_year_is_known(self):
        candles, unusual = example(900)
        with mock.patch.object(ms.ao, "live_signals", return_value=pd.DataFrame({"anomaly": unusual})):
            live = ms.live_signals(candles, "BTC-USD")
        self.assertTrue(np.isfinite(live).all().all())
        self.assertEqual((len(live), live.index[-1]), (900 - 365, candles.index[-1]))


if __name__ == "__main__":
    unittest.main()
