"""
Offline tests for the price bounds and the four-input quaternion model.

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

import price_bounds as pb
import sentiment_qnn as sq
from test_range_verdict import make_candles


class Bounds(unittest.TestCase):
    def setUp(self):
        self.candles = make_candles(200)
        patch = mock.patch.object(pb, "MIN_HISTORY", 60)
        patch.start()
        self.addCleanup(patch.stop)

    def test_same_as_an_ordinary_fit_on_the_days_before(self):
        up, down = pb.moves(self.candles)
        known = np.column_stack(
            [np.ones(200)] + [m.rolling(d).mean() for m in (up, down) for d in pb.SPANS])
        t = 150
        rows = np.arange(30, t)  # Each row's target is the day after it, so at most day t.
        weights = np.linalg.lstsq(known[rows], down.to_numpy()[rows + 1], rcond=None)[0]
        expected = self.candles["Close"].iloc[t] * np.exp(-(known[t] @ weights))
        self.assertAlmostEqual(pb.forecast_bounds(self.candles)["low"].iloc[t], expected, places=6)

    def test_bounds_sit_around_the_close(self):
        bounds = pb.forecast_bounds(self.candles).dropna()
        close = self.candles["Close"][bounds.index]
        self.assertGreater(len(bounds), 100)
        self.assertTrue(((bounds["high"] >= close) & (bounds["low"] <= close)).all())

    def test_later_days_do_not_change_earlier_bounds(self):
        later = self.candles.copy()
        later.iloc[150:] *= 3
        pd.testing.assert_frame_equal(
            pb.forecast_bounds(self.candles)[:150], pb.forecast_bounds(later)[:150])


class Model(unittest.TestCase):
    STARTS = ["2024-05-20", "2024-06-20"]

    def setUp(self):
        self.candles = make_candles(200)
        days = self.candles.index[100:]
        self.sentiment = pd.Series(np.random.default_rng(2).normal(0, 0.1, 100), index=days)

    def run_one(self, *job, candles=None, sentiment=None):
        candles = self.candles if candles is None else candles
        sentiment = self.sentiment if sentiment is None else sentiment
        with mock.patch.object(pb, "MIN_HISTORY", 60):
            inputs = sq.daily_inputs(candles, sentiment)
        end = str(candles.index[-1].date())
        with mock.patch.multiple(sq, _inputs=inputs, _close=candles["Close"][inputs.index], END=end,
                                 PERIOD_STARTS=self.STARTS, SEQUENCE_LENGTH=5, MAX_EPOCHS=2):
            return sq.run_one(*job)

    def test_inputs_are_the_four_requested_and_complete(self):
        with mock.patch.object(pb, "MIN_HISTORY", 60):
            inputs = sq.daily_inputs(self.candles, self.sentiment)
        self.assertEqual(list(inputs), ["price", "high", "low", "sentiment"])
        self.assertTrue(np.isfinite(inputs.to_numpy()).all())
        np.testing.assert_array_equal(inputs["sentiment"], self.sentiment)

    def test_both_models_have_about_the_same_number_of_weights(self):
        qnn, lstm = (sq.build_model(kind).count_params() for kind in sq.MODELS)
        self.assertLess(abs(lstm / qnn - 1), 0.05)

    def test_predictions_use_nothing_from_later(self):
        """Real training; changing days after the period must change nothing."""
        candles, sentiment = self.candles.copy(), self.sentiment.copy()
        candles.loc[self.STARTS[1]:] *= 3
        sentiment.loc[self.STARTS[1]:] = 1
        for kind in sq.MODELS:
            with self.subTest(kind):
                first = self.run_one(kind, "news", 0, 1)
                self.assertTrue(np.isfinite(first["predicted"]).all())
                self.assertEqual((first["date"].iloc[0], first["date"].iloc[-1]),
                                 (self.STARTS[0], "2024-06-19"))
                np.testing.assert_allclose(first["today"].iloc[1:], first["actual"].iloc[:-1])
                pd.testing.assert_frame_equal(
                    first, self.run_one(kind, "news", 0, 1, candles=candles, sentiment=sentiment))

    def test_a_forecast_ignores_its_own_days_sentiment(self):
        sentiment = self.sentiment.copy()
        sentiment.iloc[-1] = 5
        np.testing.assert_array_equal(
            self.run_one("qnn", "news", 1, 1)["predicted"],
            self.run_one("qnn", "news", 1, 1, sentiment=sentiment)["predicted"])

    def test_only_the_news_arms_see_sentiment(self):
        other = -self.sentiment ** 3
        for arm, same in (("none", True), ("news", False), ("shuffled", False)):
            with self.subTest(arm):
                a, b = (self.run_one("qnn", arm, 0, 1, sentiment=s)["predicted"] for s in (self.sentiment, other))
                self.assertEqual(np.allclose(a, b, rtol=1e-9), same)


if __name__ == "__main__":
    unittest.main()
