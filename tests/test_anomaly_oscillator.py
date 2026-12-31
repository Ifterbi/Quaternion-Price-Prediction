"""
Offline tests for the anomaly oscillator.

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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import anomaly_oscillator as ao
from trading_rules import COST


def shocked_candles(seed, n=1500, strength=0.0):
    """Quiet days with a few shocks.  With *strength*, prices then swing back for five days."""
    rng = np.random.default_rng(seed)
    move, drift = np.zeros(n), np.zeros(n + 6)
    for i in range(n):
        shock = rng.random() < 0.07
        move[i] = 0.03 * (drift[i] + rng.normal() * (3 if shock else 0.8))
        if shock and abs(move[i]) > 0.06:
            drift[i + 1:i + 6] = -np.sign(move[i]) * strength
    close = 100 * np.exp(np.cumsum(move))
    open_ = np.r_[100, close[:-1]]
    return pd.DataFrame({
        "Open": open_, "High": np.maximum(open_, close) * np.exp(rng.uniform(0, 0.01, n)),
        "Low": np.minimum(open_, close) / np.exp(rng.uniform(0, 0.01, n)), "Close": close,
        "Volume": np.exp(rng.normal(0, 0.3, n)),
    }, index=pd.date_range("2018-01-01", periods=n))


class Inputs(unittest.TestCase):
    def test_later_days_do_not_change_earlier_inputs(self):
        candles = shocked_candles(1, 400)
        later = candles.copy()
        later.iloc[300:] *= 3
        pd.testing.assert_frame_equal(ao.compute_features(candles)[:300], ao.compute_features(later)[:300])

    def test_inputs_do_not_depend_on_the_price_level(self):
        candles = shocked_candles(1, 400)
        a, b = ao.compute_features(candles), ao.compute_features(candles * 1000)
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertTrue(np.isfinite(a.iloc[70:].to_numpy()).all())

    def test_a_crash_is_abnormal_and_a_quiet_day_is_not(self):
        candles = shocked_candles(1, 400)
        candles.iloc[-1, candles.columns.get_loc("Close")] = candles["Close"].iloc[-2] * 0.7
        candles.iloc[-1, candles.columns.get_loc("Low")] = candles["Close"].iloc[-2] * 0.69
        abnormal = ao.is_abnormal(ao.compute_features(candles))
        self.assertTrue(abnormal.iloc[-1])
        self.assertLess(abnormal.iloc[70:].mean(), 0.3)

    def test_gaps_are_filled_from_training_figures(self):
        scaling = {"median": np.array([2.0, 5.0]), "mean": np.array([1.0, 5.0]), "std": np.array([1.0, 1.0])}
        np.testing.assert_allclose(ao.clean(np.array([[np.nan, 99.0]]), scaling), [[1, ao.LIMIT]], atol=1e-5)

    def test_outcomes_are_known_before_the_next_part(self):
        data = {i: ao.prepare(shocked_candles(i, 600 + 100 * i)) for i in range(2)}
        start = pd.Timestamp("2019-06-01")
        for ticker, rows in ao.split_rows(data, start).items():
            days = data[ticker]["days"]
            self.assertLess(days[rows["train"][-1] + ao.HORIZON - 1], days[rows["validation"][0]])
            self.assertLess(days[rows["validation"][-1] + ao.HORIZON - 1], start)


class Fusion(unittest.TestCase):
    def test_a_normal_day_is_silent_at_full_weight(self):
        self.assertEqual(ao.fuse(0.9, 0.0, 1.0), 0)
        self.assertEqual(ao.fuse(0.9, 0.0, 0.0), 0.9)
        self.assertEqual(ao.fuse(-0.9, 1.0, 1.0), -0.9)

    def test_the_chosen_level_becomes_the_common_one(self):
        out = ao.to_common_level(np.array([-1, -0.6, 0, 0.6, 1]), 0.6)
        np.testing.assert_allclose(out[1:4], [-ao.BUY, 0, ao.BUY])
        self.assertTrue((np.abs(out) <= 1).all())

    def test_a_trade_closes_after_five_days_without_a_signal(self):
        oscillator = np.array([0, 0.5, 0, 0, 0, 0, 0, -0.5, 0.5, 0])
        np.testing.assert_array_equal(ao.trade(oscillator), [0, 1, 1, 1, 1, 1, 0, -1, 1, 1])

    def test_picks_the_weight_that_ignores_bad_normal_days(self):
        """Directions are right on anomalies and wrong otherwise."""
        rng = np.random.default_rng(0)
        returns, anomaly = rng.normal(0, 0.02, 1000), np.tile([1.0] + [0.0] * 9, 100)
        validation = pd.DataFrame({
            "ticker": "A", "date": np.arange(1000), "next_return": returns, "anomaly": anomaly,
            "lstm": np.sign(returns) * np.where(anomaly == 1, 0.9, -0.9)})
        validation.loc[anomaly == 1, "next_return"] = np.sign(returns[anomaly == 1]) * 0.2
        self.assertGreater(ao.pick_fusion(validation, "lstm")[0], 0.1)

    def test_fade_goes_against_big_moves_only(self):
        np.testing.assert_array_equal(ao.fade(np.array([0.95, 0.95, 0.5]), np.array([-3, 3, -3])), [1, -1, 0])

    def test_normal_and_abnormal_days_weigh_the_same(self):
        abnormal = np.array([True] + [False] * 9)
        weights = ao.balance(abnormal)
        self.assertAlmostEqual(weights[abnormal].sum(), weights[~abnormal].sum())


class Learning(unittest.TestCase):
    def test_finds_anomalies_and_what_follows_them(self):
        data = {i: ao.prepare(shocked_candles(i, strength=0.8)) for i in range(5)}
        start = pd.Timestamp("2021-01-01")
        frames = []
        with mock.patch.multiple(ao, MAX_EPOCHS=25, LSTM_RATE=3e-3, SEQUENCE_LENGTH=5):
            networks, scaling, _ = ao.train(data, start, 1)
            for d in data.values():
                rows = np.arange(d["days"].searchsorted(start), len(d["days"]) - ao.HORIZON)
                frames.append(ao.judge(networks, scaling, d, rows).assign(
                    abnormal=d["abnormal"][rows], ahead=d["ahead"][rows]))
        days = pd.concat(frames)
        self.assertGreater(ao.ranking_skill(days["anomaly"], days["abnormal"].to_numpy()), 0.75)
        days = days[days["abnormal"]]
        self.assertGreater(ao.ranking_skill(days["lstm"], (days["ahead"] > 0).to_numpy()), 0.65)


class Periods(unittest.TestCase):
    def test_nothing_from_later_days_is_used_and_the_app_carries_on(self):
        candles = {t: shocked_candles(i, 500) for i, t in enumerate(("AAA", "BBB"))}
        days = candles["AAA"].index
        cut = days[450]
        changed = {t: c.copy() for t, c in candles.items()}
        for c in changed.values():
            c.loc[cut:] = c.loc[cut:].to_numpy()[::-1] * 3
        with tempfile.TemporaryDirectory() as folder, mock.patch.multiple(
                ao, GROUPS={"coins": ["AAA", "BBB"]}, PERIODS={"coins": [str(days[i].date()) for i in (350, 420)]},
                SEEDS=[1], MAX_EPOCHS=2, SEQUENCE_LENGTH=3, LIVE_FOLDER=folder, RESULTS_PATH=os.path.join(folder, "r.csv"),
                FUSION_PATH=os.path.join(folder, "f.csv")):
            results = {}
            for name, source in (("changed", changed), ("real", candles)):  # The real weights stay saved.
                with mock.patch.object(ao, "_data", {t: ao.prepare(c) for t, c in source.items()}):
                    results[name], picks = ao.combine(pd.concat([ao.run_one("coins", p, 1) for p in (0, 1)]))
            a, b = results["real"], results["changed"]
            before = (a["date"] < cut).to_numpy()
            pd.testing.assert_frame_equal(a[before][ao.MODELS[:3]], b[before][ao.MODELS[:3]])
            self.assertFalse(np.allclose(a[~before]["fusion"], b[~before]["fusion"]))

            # Hide the last 30 tested days: the saved networks must reproduce them.
            full = a[a["ticker"] == "AAA"]
            full.iloc[:-30].to_csv(ao.RESULTS_PATH, index=False)
            picks.to_csv(ao.FUSION_PATH, index=False)
            live = ao.live_signals(candles["AAA"], "AAA")
            np.testing.assert_allclose(live["oscillator"].iloc[:-1], full["fusion"], atol=1e-4)
            self.assertEqual(live.index[-1], days[-1])
            with self.assertRaisesRegex(ValueError, "only trained for"):
                ao.live_signals(candles["AAA"], "AAPL")


class Verdict(unittest.TestCase):
    def results(self, skill):
        rng = np.random.default_rng(4)
        days, frames = pd.date_range("2019-01-01", periods=1600), []
        for ticker in ("A", "B"):
            returns = rng.normal(0, 0.02, 1600)
            right = {m: rng.random(1600) < 0.5 + (skill if m == "fusion" else 0) for m in ao.MODELS}
            frames.append(pd.DataFrame({
                "ticker": ticker, "date": days, "period": np.arange(1600) // 200, "next_return": returns,
                "ahead": returns, "abnormal": 0.0 + (np.arange(1600) % 5 == 0), "direction": returns,
                **{m: np.sign(returns) * np.where(right[m], 0.8, -0.8) for m in ao.MODELS}}))
        return ao.summarise(pd.concat(frames), ["A", "B"])

    def test_luck_and_skill_are_told_apart(self):
        lucky, skilled = self.results(0.0), self.results(0.2)
        self.assertEqual((lucky["timing_real"], lucky["beats_holding"]["both ways"]), (False, False))
        self.assertEqual((skilled["timing_real"], skilled["beats_holding"]["both ways"]), (True, True))
        self.assertAlmostEqual(skilled["skill"]["all days"]["skill"], 1.0)

    def test_costs_are_taken_off(self):
        results = pd.DataFrame({
            "ticker": "A", "date": pd.date_range("2020-01-01", periods=40), "period": 0, "next_return": 0.0,
            "ahead": np.arange(40.0), "abnormal": 1.0, "direction": 0.5, **{m: 0.5 for m in ao.MODELS}})
        table = ao.summarise(results, ["A"])["table"]
        self.assertAlmostEqual(table.loc["fusion, both ways", "worst_fall"], -COST * 100)


if __name__ == "__main__":
    unittest.main()
