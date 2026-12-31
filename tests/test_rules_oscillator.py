"""
Offline tests for the biquaternion oscillator.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import rules_oscillator as ro
import trading_rules as tr
from test_range_verdict import make_candles


class Inputs(unittest.TestCase):
    def test_eight_values_and_a_vote_known_after_a_year(self):
        candles = make_candles(900)
        eight, vote = tr.compute_eight(candles), tr.compute_vote(candles)
        self.assertEqual((list(eight), eight.shape[1]), (tr.EIGHT, 8))
        self.assertTrue(np.isfinite(eight.iloc[400:].to_numpy()).all())
        self.assertTrue(vote.iloc[400:].between(-1, 1).all())

    def test_vote_is_one_when_everything_holds(self):
        everything = pd.DataFrame(1.0, index=[0], columns=tr.KEYS)
        nothing = everything * 0
        nothing["trend_12m"] = -1.0
        for positions, vote in ((everything, 1), (nothing, -1)):
            with mock.patch.object(tr, "compute_positions", return_value=positions):
                self.assertEqual(tr.compute_vote(None).iloc[0], vote)


class Network(unittest.TestCase):
    def test_sizes_are_alike(self):
        sizes = {k: ro.build_model(k).count_params() for k in ro.NETWORKS}
        self.assertEqual(sizes, {"biquaternion": 801, "quaternion": 889, "lstm": 771})

    def test_loss_is_the_growth_after_costs(self):
        raw, returns = np.array([[0.5], [-1.0], [2.0]]), np.array([[0.1], [0.2], [-0.05]])
        position = np.tanh(raw[:, 0])
        growth = np.log1p(position * returns[:, 0]).mean() - tr.COST * np.abs(np.diff(position)).mean()
        self.assertAlmostEqual(float(ro.lost_growth(tf.constant(returns), tf.constant(raw))), -growth)

    def test_learns_a_planted_pattern(self):
        """When one input gives away the next day, trading on it must pay."""
        rng = np.random.default_rng(0)
        inputs = pd.DataFrame(rng.normal(size=(1500, 8)), index=pd.date_range("2020-01-01", periods=1500))
        returns = 0.02 * np.sign(inputs[3].to_numpy()) * np.where(rng.random(1500) < 0.8, 1, -1)
        with mock.patch.multiple(ro, SEQUENCE_LENGTH=5, MAX_EPOCHS=40):
            model, scaling = ro.train("biquaternion", inputs, returns, 1200, 1)
            position = ro.trade(ro.oscillate(model, scaling, inputs, np.arange(1200, 1500)))
        self.assertGreater(np.mean(position == np.sign(returns[1200:])), 0.65)


class Periods(unittest.TestCase):
    def test_nothing_from_later_days_is_used_and_the_app_carries_on(self):
        candles = make_candles(800)
        cut = candles.index[700]
        changed = candles.copy()
        changed.loc[cut:] = changed.loc[cut:].to_numpy()[::-1] * 3
        starts = [str(candles.index[i].date()) for i in (600, 650)]

        def prices(c):
            close = c["Close"].astype(float)
            return {"BTC-USD": (tr.compute_eight(c), (close.shift(-1) / close - 1).to_numpy())}

        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(
                ro, PERIODS={"BTC-USD": starts}, SEQUENCE_LENGTH=5, MAX_EPOCHS=2, SEEDS=[1],
                LIVE_FOLDER=folder, RESULTS_PATH=os.path.join(folder, "results.csv")):
            runs = {}
            for name, c in (("changed", changed), ("real", candles)):  # The real weights stay saved.
                with mock.patch.object(ro, "_prices", prices(c)):
                    runs[name] = pd.concat([ro.run_one("BTC-USD", "biquaternion", p, 1) for p in (0, 1)])
            before = (runs["real"]["date"] < str(cut.date())).to_numpy()
            a, b = (runs[k]["oscillator"].to_numpy() for k in ("real", "changed"))
            np.testing.assert_array_equal(a[before], b[before])
            self.assertFalse(np.array_equal(a[~before], b[~before]))
            self.assertEqual(before.sum(), 100)

            # Hide the last 30 tested days: the saved networks must reproduce them.
            runs["real"].iloc[:-30].to_csv(ro.RESULTS_PATH, index=False)
            live = ro.live_oscillator(candles, "BTC-USD")
            np.testing.assert_allclose(live.iloc[:-1], a, atol=1e-5)
            self.assertEqual(live.index[-1], candles.index[-1])
            with self.assertRaisesRegex(ValueError, "only trained for"):
                ro.live_oscillator(candles, "AAPL")


class Trading(unittest.TestCase):
    def test_a_trade_stays_open_until_the_opposite_signal(self):
        oscillator = np.array([0.1, 0.5, 0.0, -0.2, -0.4, 0.2, 0.31])
        np.testing.assert_array_equal(ro.trade(oscillator), [0, 1, 1, 1, -1, -1, 1])

    def test_each_trade(self):
        position = np.array([0.0, 1, 1, -1, -1])
        trades = ro.each_trade(position, np.array([0, 0.1, 0.1, -0.2, 0.1]))
        np.testing.assert_allclose(trades, [0.21, -0.12])

    def results(self, skill):
        rng = np.random.default_rng(4)
        days = pd.date_range("2019-01-01", periods=1600)
        returns = rng.normal(0, 0.02, 1600)
        frames = []
        for model in ro.MODELS:
            right = rng.random(1600) < 0.5 + (skill if model == "biquaternion" else 0)
            frames.append(pd.DataFrame({
                "ticker": "BTC-USD", "model": model, "period": np.arange(1600) // 200, "seed": 1,
                "date": days.strftime("%Y-%m-%d"), "next_return": returns,
                "oscillator": np.sign(returns) * np.where(right, 0.8, -0.8)}))
        s = ro.summarise(pd.concat(frames), "BTC-USD")
        return s["timing_real"], s["beats_holding"]["both ways"]

    def test_verdicts(self):
        self.assertEqual(self.results(0.0), (False, False))
        self.assertEqual(self.results(0.2), (True, True))


if __name__ == "__main__":
    unittest.main()
