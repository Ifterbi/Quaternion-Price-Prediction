"""
Offline tests for the indicators and the signal model.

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

import sentiment_qnn
import signal_qnn as sig
from indicators import INDICATORS, compute_indicators
from test_range_verdict import make_candles


class Indicators(unittest.TestCase):
    def test_same_as_wilders_step_by_step_formulas(self):
        candles = make_candles(400)
        h, l, c = (candles[k].to_numpy() for k in ("High", "Low", "Close"))
        gain = loss = tr = plus = minus = dx = 0.0
        for t in range(1, 400):
            rise, fall = h[t] - h[t - 1], l[t - 1] - l[t]
            true_range = max(h[t], c[t - 1]) - min(l[t], c[t - 1])
            gain += (max(c[t] - c[t - 1], 0) - gain) / 14
            loss += (max(c[t - 1] - c[t], 0) - loss) / 14
            tr += (true_range - tr) / 14
            plus += ((rise if rise > fall and rise > 0 else 0) - plus) / 14
            minus += ((fall if fall > rise and fall > 0 else 0) - minus) / 14
            dx += (100 * abs(plus - minus) / (plus + minus or 1) - dx) / 14
        last = compute_indicators(candles).iloc[-1]
        self.assertAlmostEqual(last["rsi"], 100 - 100 / (1 + gain / loss), places=4)
        self.assertAlmostEqual(last["atr"], tr / c[-1], places=6)
        self.assertAlmostEqual(last["adx"], dx, places=4)
        volume = candles["Volume"]
        self.assertAlmostEqual(last["volume"], np.log(volume.iloc[-1] / volume.iloc[-20:].mean()))

    def test_later_days_do_not_change_earlier_values(self):
        candles = make_candles()
        later = candles.copy()
        later.iloc[150:] *= 3
        pd.testing.assert_frame_equal(compute_indicators(candles)[:150], compute_indicators(later)[:150])

    def test_there_are_four_and_none_is_missing_after_warming_up(self):
        values = compute_indicators(make_candles())
        self.assertEqual(list(values), INDICATORS)
        self.assertEqual(values.shape[1], 4)
        self.assertTrue(np.isfinite(values.iloc[sig.WARM_UP:].to_numpy()).all())


class Periods(unittest.TestCase):
    STARTS = ["2024-06-20", "2024-07-20"]

    def run_on(self, candles, function, *args):
        with mock.patch.multiple(sentiment_qnn, SEQUENCE_LENGTH=5, MAX_EPOCHS=2), \
                mock.patch.multiple(sig, _candles=candles, PERIOD_STARTS=self.STARTS):
            return function(*args)

    def test_training_outcomes_are_known_before_the_test_period(self):
        candles = make_candles()
        train, test = self.run_on(candles, sig.split_rows, candles.index, 0)
        self.assertEqual(str(candles.index[test[0]].date()), self.STARTS[0])
        self.assertLess(train[-1] + sig.HORIZON, test[0])
        _, last = self.run_on(candles, sig.split_rows, candles.index, 1)
        self.assertEqual(last[0], test[-1] + 1)
        self.assertEqual(last[-1] + sig.HORIZON, len(candles) - 1)

    def test_a_chance_uses_nothing_from_later_days(self):
        """Real training; scrambling prices after a day must not move that day's chance."""
        candles = make_candles()
        changed = candles.copy()
        changed.loc["2024-07-01":] *= np.linspace(3, 1, len(changed.loc["2024-07-01":]))[:, None]
        for function, *args in [(sig.run_one, "qnn", 0, 1), (sig.run_one, "lstm", 0, 1), (sig.run_simple, 0)]:
            with self.subTest(args=args):
                a, b = (self.run_on(c, function, *args) for c in (candles, changed))
                self.assertTrue(a["chance"].between(0, 1).all())
                before = (a["date"] < "2024-07-01").to_numpy()
                np.testing.assert_array_equal(a["chance"][before], b["chance"][before])
                if "qnn" in args:
                    self.assertFalse(np.array_equal(a["chance"][~before], b["chance"][~before]))

    def test_outcomes_and_returns_match_the_prices(self):
        candles = make_candles()
        result = self.run_on(candles, sig.run_simple, 0)
        base = result[result["model"] == "base"].set_index("date")
        close = candles["Close"]
        day = candles.index.get_loc("2024-07-01")
        self.assertEqual(base.loc["2024-07-01", "rose"], float(close.iloc[day + 5] > close.iloc[day]))
        self.assertAlmostEqual(base.loc["2024-07-01", "next_return"], close.iloc[day + 1] / close.iloc[day] - 1)


class Figures(unittest.TestCase):
    def test_profit_follows_signals_and_pays_for_switches(self):
        profit = sig.daily_profit(np.array([0.6, 0.7, 0.4, 0.6]), np.array([0.1, 0.2, -0.5, 0.1]))
        np.testing.assert_allclose(profit, [0.1 - sig.COST, 0.2, -sig.COST, 0.1 - sig.COST])

    def test_ranking_skill(self):
        rose = np.array([0, 0, 1, 1])
        self.assertEqual(sig.ranking_skill(np.array([0.1, 0.2, 0.3, 0.4]), rose), 1)
        self.assertEqual(sig.ranking_skill(np.array([0.4, 0.3, 0.2, 0.1]), rose), 0)
        self.assertEqual(sig.ranking_skill(np.full(4, 0.5), rose), 0.5)

    def test_worst_fall_counts_from_the_starting_money(self):
        self.assertAlmostEqual(sig.trading_figures(np.array([-0.5, 0.1]))["worst_fall"], -50)


class Rule(unittest.TestCase):
    def verdict(self, **skill):
        """Verdicts when each model leans the right way by the given amount."""
        rng = np.random.default_rng(0)
        days = pd.date_range("2019-01-01", periods=600).strftime("%Y-%m-%d")
        rose = rng.integers(0, 2, 600)
        frames = [pd.DataFrame({
            "model": m, "period": np.arange(600) // 100, "seed": s, "date": days, "rose": rose,
            "chance": 0.5 + skill.get(m, 0) * (2 * rose - 1) + rng.normal(0, 0.02, 600),
            "next_return": rng.normal(0, 0.03, 600),
        }) for m in (*sig.MODELS, *sig.SIMPLE) for s in ((1, 2, 3) if m in sig.MODELS else (0,))]
        s = sig.summarise(pd.concat(frames, ignore_index=True))
        return s["informative"], s["layer_worth_it"]

    def test_no_skill(self):
        self.assertEqual(self.verdict(), (False, False))

    def test_all_models_equally_good(self):
        self.assertEqual(self.verdict(qnn=0.05, lstm=0.05, line=0.05), (True, False))

    def test_quaternion_model_best(self):
        self.assertEqual(self.verdict(qnn=0.1, lstm=0.05, line=0.05), (True, True))
        self.assertEqual(self.verdict(qnn=0.1, lstm=0.05, line=0.15), (True, False))


if __name__ == "__main__":
    unittest.main()
