"""
Offline tests for the sentiment verdict: the periods, the comparison, the rule.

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

import sentiment_verdict as sv
from sentiment_features import SENTIMENT_FEATURES
from test_pipeline import make_ohlcv


def fake_results(news_error, none_error=0.02, copy_error=0.02, seed=0):
    """Results with roughly the given relative errors per arm."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2022-02-01", periods=600)
    frames = []
    for arm, size in (("none", none_error), ("news", news_error), ("shuffled", none_error)):
        for s in (1, 2):
            actual = np.full(len(days), 100.0)
            frames.append(pd.DataFrame({
                "model": "lstm", "arm": arm, "period": np.arange(len(days)) // 100, "seed": s,
                "date": days.strftime("%Y-%m-%d"), "actual": actual,
                "today": actual * (1 + copy_error),
                "predicted": actual * (1 + size + rng.normal(0, 0.002, len(days))),
            }))
    return pd.concat(frames, ignore_index=True)


class Rule(unittest.TestCase):
    def passes(self, **kwargs):
        return sv.summarise(fake_results(**kwargs))["lstm"]["passes"]

    def test_clear_gain_over_both_passes(self):
        self.assertTrue(self.passes(news_error=0.015))

    def test_beating_only_one_of_the_two_fails(self):
        self.assertFalse(self.passes(news_error=0.015, none_error=0.02, copy_error=0.01))
        self.assertFalse(self.passes(news_error=0.015, none_error=0.01, copy_error=0.02))

    def test_no_real_difference_fails(self):
        self.assertFalse(self.passes(news_error=0.02))


class Periods(unittest.TestCase):
    def test_each_period_is_tested_once_after_its_training_days(self):
        """Real training on short synthetic data; nothing after a period may matter."""
        candles = make_ohlcv(n=130)
        sentiment = pd.DataFrame(
            np.random.default_rng(0).random((130, 3)), index=candles.index, columns=SENTIMENT_FEATURES)
        starts = ["2024-03-20", "2024-04-10"]
        end = str(candles.index[-1].date())

        def run(c, s, model, period):
            with mock.patch.multiple(sv, _candles=c, _sentiment=s, PERIOD_STARTS=starts, END=end, EPOCHS=1):
                return sv.run_one(model, "news", period, 1)

        later = candles.copy()
        later.loc[starts[1]:] *= 5
        for model in sv.MODELS:
            with self.subTest(model):
                first, second = (run(candles, sentiment, model, p) for p in (0, 1))
                self.assertEqual((first["date"].iloc[0], first["date"].iloc[-1]), (starts[0], "2024-04-09"))
                self.assertEqual((second["date"].iloc[0], second["date"].iloc[-1]), (starts[1], end))
                np.testing.assert_allclose(first["today"].iloc[1:], first["actual"].iloc[:-1])
                pd.testing.assert_frame_equal(first, run(later, sentiment, model, 0))


if __name__ == "__main__":
    unittest.main()
