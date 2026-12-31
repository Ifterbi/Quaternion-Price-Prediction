"""
Offline tests for the likely range and the risk rule.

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

import risk_plan as rp
import risk_verdict as rv


def random_candles(days=3000, seed=0):
    """Prices whose swings grow and shrink over months, as real ones do."""
    rng = np.random.default_rng(seed)
    size = 0.02 * np.exp(np.sin(np.arange(days) / 60))
    close = 100 * np.exp(np.cumsum(rng.normal(0, 1, days) * size))
    before = np.concatenate([[100], close[:-1]])
    wick = lambda: 1 + np.abs(rng.normal(0, 0.5, days)) * size
    return pd.DataFrame({
        "Open": before, "High": np.maximum(before, close) * wick(),
        "Low": np.minimum(before, close) / wick(), "Close": close, "Volume": 1.0,
    }, index=pd.date_range("2015-01-01", periods=days))


class Causal(unittest.TestCase):
    def test_later_days_change_nothing_earlier(self):
        candles = random_candles(1500)
        later = candles.copy()
        later.iloc[1200:] = later.iloc[1200:].to_numpy()[::-1] * 3
        cut = candles.index[1199]
        for function in (rp.risk_plan, rp.likely_range, lambda c: rp.likely_range(c, 7)):
            a, b = function(candles).loc[:cut], function(later).loc[:cut]
            self.assertTrue(np.isfinite(a.iloc[-1]).all())
            pd.testing.assert_frame_equal(a, b)


class Range(unittest.TestCase):
    def test_reach_looks_at_the_next_days_only(self):
        candles = pd.DataFrame({"High": [9, 12, 15, 11.0], "Low": [1, 8, 9, 5.0], "Close": [10.0] * 4})
        up, down = rp.reach(candles, 2)
        np.testing.assert_allclose(np.exp(up[:2]), [1.5, 1.5])
        np.testing.assert_allclose(np.exp(-down[:2]), [0.8, 0.5])
        self.assertTrue(up[2:].isna().all())

    def test_price_stays_inside_about_80_percent_and_the_forecast_helps(self):
        candles = random_candles()
        table = rv.test_range(candles)
        self.assertTrue(table["inside_%"].between(75, 85).all(), table)
        self.assertLess(table.loc["day", "gap_high"], 0)

    def test_score_adds_a_penalty_for_misses(self):
        scores = rp.range_score(random_candles(1500), 1, True).dropna()
        inside = scores["inside"] == 1
        np.testing.assert_allclose(scores["score"][inside], scores["width"][inside])
        self.assertTrue((scores["score"][~inside] > scores["width"][~inside]).all())


class Rule(unittest.TestCase):
    def test_holds_nothing_below_the_average_and_never_more_than_all(self):
        candles = random_candles()
        plan = rp.risk_plan(candles)
        below = candles["Close"][plan.index] <= plan["average"]
        self.assertTrue((plan["both"][below] == 0).all() and (plan["both"][~below] > 0).all())
        self.assertTrue(plan[["trend", "size", "both"]].stack().between(0, 1).all())

    def test_holds_less_when_bigger_moves_are_expected(self):
        plan = rp.risk_plan(random_candles())
        wild = plan["expected"] > 1.5 * plan["usual"]
        calm = plan["expected"] < plan["usual"]
        self.assertLess(plan["size"][wild].max(), 0.8)
        self.assertGreater(plan["size"][calm].min(), 0.89)

    def test_small_changes_cause_no_trade_but_selling_out_does(self):
        np.testing.assert_allclose(rp._steady(np.array([0.5, 0.55, 0.65, 0.6, 0.05, 0.0, 0.05, 0.2])),
                                   [0.5, 0.5, 0.65, 0.65, 0.05, 0.0, 0.0, 0.2])

    def test_interest_is_earned_only_on_money_not_held(self):
        candles = random_candles(1200)
        table = rv.test_rule(candles, pd.Series(5.0, index=candles.index))
        self.assertAlmostEqual(table.loc["hold", "with_interest"], table.loc["hold", "yearly_return"])
        self.assertGreater(table.loc["trend", "with_interest"], table.loc["trend", "yearly_return"])


if __name__ == "__main__":
    unittest.main()
