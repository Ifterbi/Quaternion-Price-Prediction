"""
Offline tests for the trading rules and their backtest.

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

import rules_verdict as rv
import trading_rules as tr
from test_range_verdict import make_candles


def path(prices, freq="D"):
    """Candles with no wicks that follow *prices*."""
    index = pd.date_range("2020-01-01", periods=len(prices), freq=freq)
    p = np.asarray(prices, dtype=float)
    return pd.DataFrame({"Open": p, "High": p, "Low": p, "Close": p, "Volume": 1.0}, index=index)


class Positions(unittest.TestCase):
    def test_later_days_change_nothing_earlier(self):
        candles = make_candles(900)
        later = candles.copy()
        later.iloc[700:] = later.iloc[700:].to_numpy()[::-1] * 3
        for function in (tr.compute_positions, tr.compute_lines, tr.compute_values):
            with self.subTest(function.__name__):
                pd.testing.assert_frame_equal(function(candles)[:700], function(later)[:700])

    def test_every_rule_has_a_position_after_a_year_and_a_month(self):
        candles = make_candles(900)
        for frame in (tr.compute_positions(candles), tr.compute_values(candles)):
            self.assertTrue(np.isfinite(frame.iloc[400:].to_numpy()).all())
        self.assertEqual(list(tr.compute_positions(candles)), tr.KEYS)
        self.assertEqual(len(tr.VALUES) % 4, 0)
        self.assertEqual({line for r in tr.RULES for line in r.lines}, set(tr.compute_lines(candles)))

    def test_trend_rules_hold_in_a_rise_and_leave_in_a_fall(self):
        up = np.exp(np.linspace(0, 2, 800))
        rising, falling = (tr.compute_positions(path(p)).iloc[-1] for p in (up, up[::-1]))
        for key in ("momentum", "high_52w", "trend_10m", "trend_12m", "ma_50", "ma_150", "ma_200", "fibonacci"):
            with self.subTest(key):
                self.assertEqual(rising[key], 1)
                self.assertEqual(falling[key], -1 if key == "trend_12m" else 0)
        for key in ("reversal_1w", "reversal_1m"):
            self.assertEqual((rising[key], falling[key]), (0, 1))

    def test_momentum_leaves_out_the_latest_month(self):
        # A rise for a year, then a crash in the last two weeks.
        prices = np.concatenate([np.linspace(100, 200, 620), np.linspace(190, 50, 14)])
        candles = path(prices)
        self.assertEqual(tr.compute_positions(candles)["momentum"].iloc[-1], 1)
        self.assertGreater(tr.compute_values(candles)["momentum"].iloc[-1], 0)
        self.assertLess(tr.compute_values(candles)["trend_12m"].iloc[-1], 0)

    def test_slow_rules_change_only_on_the_first_day_of_a_month(self):
        positions = tr.compute_positions(make_candles(900))
        for key in ("momentum", "trend_10m", "trend_12m", "reversal_1m"):
            changed = positions[key].dropna().diff().fillna(0) != 0
            self.assertTrue((changed.index[changed].day == 1).all(), key)
        weekly = positions["reversal_1w"].dropna().diff().fillna(0) != 0
        self.assertTrue(weekly.any() and (weekly.index[weekly].dayofweek == 0).all())

    def test_rsi_holds_from_oversold_to_overbought(self):
        rng = np.random.default_rng(0)
        candles = path(100 * np.exp(np.cumsum(rng.normal(0, 0.02, 900))))
        rsi, position = tr._measure(candles)["rsi"], tr.compute_positions(candles)["rsi"]
        self.assertTrue((position[rsi < 30] == 1).all() and (position[rsi > 70] == 0).all())
        middle = rsi.between(30, 70) & rsi.shift(1).notna()
        self.assertTrue((position[middle] == position.shift(1)[middle]).all())

    def test_shares_have_shorter_years_than_coins(self):
        self.assertEqual(tr.year_length(pd.date_range("2020-01-01", periods=30)), 365)
        self.assertEqual(tr.year_length(pd.bdate_range("2020-01-01", periods=30)), 252)

    def test_profit_pays_for_switches_and_earns_from_falls(self):
        profit = tr.daily_profit(np.array([1.0, 1, -1, 0]), np.array([0.1, -0.2, -0.3, 0.5]), 0.01)
        np.testing.assert_allclose(profit, [0.09, -0.2, 0.28, -0.01])

    def test_a_bet_on_a_fall_can_lose_everything_but_no_more(self):
        returns = np.random.default_rng(3).normal(0, 0.02, 300)
        returns[150] = 3.5
        self.assertEqual(tr.daily_profit(np.full(300, -1.0), returns, 0).min(), tr.WIPED_OUT)
        luck = rv.chance_of_luck(np.column_stack([np.full(300, -1.0), returns < 0]), returns, 50)
        self.assertTrue(np.isfinite(luck.to_numpy()).all())
        self.assertGreater(luck["fall_of_all"].iloc[0], 0.05)


class Luck(unittest.TestCase):
    def test_real_timing_is_told_from_being_in_the_market(self):
        rng = np.random.default_rng(1)
        returns = rng.normal(0.002, 0.02, 1500)
        noise = np.repeat(rng.integers(0, 2, (150, 4)), 10, axis=0).astype(float)
        skilled = np.where(rng.random(1500) < 0.6, returns > 0, returns < 0).astype(float)
        always = np.ones(1500)
        luck = rv.chance_of_luck(np.column_stack([noise, always, skilled]), returns, 300)
        self.assertLess(luck["return_of_all"].iloc[5], 0.02)
        self.assertLess(luck["fall_of_all"].iloc[5], 0.05)
        self.assertGreater(luck["return_of_all"].iloc[:5].min(), 0.05)

    def test_slide_moves_positions_along_and_wraps(self):
        np.testing.assert_array_equal(rv._slide(np.array([1, 2, 3]), np.array([0, 1])), [[1, 3], [2, 1], [3, 2]])


class Ranking(unittest.TestCase):
    def test_momentum_finds_the_steady_winners(self):
        rng = np.random.default_rng(2)
        prices = {}
        for i, name in enumerate("ABCDEFGHI"):
            p = 100 * np.exp(np.cumsum(rng.normal(0.0004 * i, 0.005, 1500)))
            prices[name] = path(p, freq="B")
        table = rv.test_ranking(prices)
        self.assertGreater(table.loc["momentum", "gap_low"], 0)
        self.assertLess(table.loc["reversal_1m", "yearly_return"], table.loc["momentum", "yearly_return"])


if __name__ == "__main__":
    unittest.main()
