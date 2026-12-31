"""
Offline tests for tuning the rules' thresholds.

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

import trading_rules as tr
import tune_rules as tu
from test_risk_plan import random_candles


class Thresholds(unittest.TestCase):
    def setUp(self):
        self.m = tr._measure(random_candles(1500))

    def held(self, key, **settings):
        return tr.rule_position(key, self.m, **settings).dropna()

    def test_a_margin_trades_less_and_only_outside_it(self):
        plain, wide = self.held("ma_50"), self.held("ma_50", margin=0.05)
        self.assertLess((wide.diff() != 0).sum(), (plain.diff() != 0).sum())
        gap = (self.m["close"] / self.m["average"][50] - 1)[wide.index]
        self.assertTrue((wide[gap > 0.05] == 1).all() and (wide[gap < -0.05] == 0).all())

    def test_stricter_thresholds_hold_less(self):
        for key, name, strict in [("momentum", "rise", 0.2), ("high_52w", "near", 0.98), ("fibonacci", "level", 0.236),
                                  ("reversal_1m", "drop", 0.1), ("rsi", "buy", 20), ("bollinger", "buy", -2.5)]:
            with self.subTest(key):
                self.assertLess(self.held(key, **{name: strict}).mean(), self.held(key).mean())

    def test_long_and_short_rule_waits_in_cash_between_its_thresholds(self):
        self.assertEqual(set(self.held("trend_12m")), {-1.0, 1.0})
        self.assertEqual(set(self.held("trend_12m", rise=0.2)), {-1.0, 0.0, 1.0})

    def test_every_grid_starts_with_the_usual_settings(self):
        self.assertEqual(set(tu.GRIDS), {*tr.KEYS, "oscillator"})
        for key, grid in tu.GRIDS.items():
            options = tu.choices(key)
            self.assertEqual(options[0], tu.USUAL[key])
            self.assertEqual(len(options), np.prod([len(v) for v in grid.values()]))


class Tuning(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.years = np.repeat(np.arange(2010, 2020), 365)
        self.returns = rng.normal(0, 0.02, len(self.years))
        skilled = np.where(rng.random(len(self.years)) < 0.6, self.returns > 0, self.returns < 0)
        self.positions = np.column_stack(
            [rng.integers(0, 2, len(self.years)), rng.integers(0, 2, len(self.years)), skilled]).astype(float)

    def test_finds_a_setting_that_really_is_better(self):
        r = tu.tune(self.positions, self.returns, self.years)
        self.assertEqual(set(r["picks"].values()), {2})
        self.assertEqual(list(r["picks"]), list(range(2013, 2020)))
        self.assertGreater(r["tuned"].mean(), r["usual"].mean())
        self.assertEqual(len(r["tuned"]), 7 * 365)

    def test_a_pick_uses_only_earlier_days(self):
        changed = self.returns.copy()
        changed[self.years >= 2015] *= -5
        a, b = (tu.tune(self.positions, r, self.years)["picks"] for r in (self.returns, changed))
        self.assertEqual([a[y] for y in range(2013, 2016)], [b[y] for y in range(2013, 2016)])
        self.assertNotEqual(a[2019], b[2019])

    def test_hindsight_is_at_least_as_good_as_the_usual(self):
        r = tu.tune(self.positions[:, :2], self.returns, self.years)
        self.assertGreaterEqual(tu._sharpe(r["hindsight"][:, None])[0], tu._sharpe(r["usual"][:, None])[0])

    def test_whole_run_on_one_asset(self):
        results = {"X-USD": tu.tune_asset(random_candles(2600)), "Y": tu.tune_asset(random_candles(2600, seed=1))}
        for by_rule in results.values():
            for r in by_rule.values():
                r["move"] = 0.02
        row = tu.compare(results, "rsi")
        self.assertTrue(row["low"] <= row["gap"] <= row["high"])
        self.assertGreaterEqual(row["hindsight"], row["usual"])


if __name__ == "__main__":
    unittest.main()
