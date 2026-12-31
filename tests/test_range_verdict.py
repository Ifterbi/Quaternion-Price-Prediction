"""
Offline tests for the range verdict: the inputs, the periods, the rule.

Run from the project root:
    python -m unittest discover tests
"""

import contextlib
import io
import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import range_verdict as rv
from test_pipeline import make_ohlcv


def make_candles(n=220):
    """Synthetic candles whose wicks differ from day to day."""
    candles = make_ohlcv(n)
    rng = np.random.default_rng(1)
    candles["High"] *= 1 + rng.uniform(0, 0.03, n)
    candles["Low"] *= 1 - rng.uniform(0, 0.03, n)
    return candles


class Inputs(unittest.TestCase):
    def test_candle_parts_add_up_to_the_range(self):
        candles = make_candles()
        shapes = rv.candle_shapes(candles).dropna()
        for days in rv.SPANS:
            high, low = candles["High"].rolling(days).max(), candles["Low"].rolling(days).min()
            total = shapes[f"body_{days}d"].abs() + shapes[f"upper_{days}d"] + shapes[f"lower_{days}d"]
            np.testing.assert_allclose(total, np.log(high / low)[shapes.index])

    def test_later_days_do_not_change_earlier_inputs(self):
        candles = make_candles()
        later = candles.copy()
        later.iloc[120:] *= 3
        pd.testing.assert_frame_equal(rv.candle_shapes(candles)[:120], rv.candle_shapes(later)[:120])

    def test_window_ends_the_day_before_the_target(self):
        values = np.arange(200.0)[:, None]
        window = rv.windows(values, np.array([150]))
        self.assertEqual(window.shape, (1, rv.SEQUENCE_LENGTH, 1))
        self.assertEqual((window[0, 0, 0], window[0, -1, 0]), (150 - rv.SEQUENCE_LENGTH, 149))

    def test_random_grouping_mixes_the_candles(self):
        orders = [rv.random_grouping(seed) for seed in range(20)]
        for order in orders:
            self.assertEqual(sorted(order), list(range(12)))
            for group in order.reshape(3, 4) // 4:
                self.assertLessEqual(np.bincount(group).max(), 2)
        self.assertGreater(len({tuple(o) for o in orders}), 15)


class Models(unittest.TestCase):
    def test_all_arms_have_about_the_same_number_of_weights(self):
        weights = {arm: rv.build_model(arm).count_params() for arm in rv.ARMS}
        self.assertEqual(weights["quaternion"], weights["regrouped"])
        self.assertLess(abs(weights["real"] / weights["quaternion"] - 1), 0.01)


class Periods(unittest.TestCase):
    def test_each_period_is_tested_once_after_its_training_days(self):
        """Real training on short synthetic data; nothing after a period may matter."""
        candles = make_candles()
        starts = ["2024-06-10", "2024-07-10"]

        def run(c, function, *args):
            with mock.patch.multiple(rv, _candles=c, PERIOD_STARTS=starts, MAX_EPOCHS=1,
                                     SEQUENCE_LENGTH=5):
                return function(*args)

        later = candles.copy()
        later.loc[starts[1]:, "High"] *= 5
        later.loc[starts[1]:, "Volume"] *= 5
        jobs = [(rv.run_one, arm, 0, 1) for arm in rv.ARMS] + [(rv.run_simple, 0)]
        for function, *args in jobs:
            with self.subTest(args=args):
                first = run(candles, function, *args)
                self.assertTrue(np.isfinite(first["predicted"]).all())
                self.assertEqual((first["date"].min(), first["date"].max()), (starts[0], "2024-07-09"))
                pd.testing.assert_frame_equal(first, run(later, function, *args))
        second = run(candles, rv.run_simple, 1)
        self.assertEqual((second["date"].min(), second["date"].max()),
                         (starts[1], str(candles.index[-1].date())))

    def test_copy_repeats_the_day_before(self):
        candles = make_candles()
        with mock.patch.multiple(rv, _candles=candles, PERIOD_STARTS=["2024-06-10"]):
            result = rv.run_simple(0)
        copy = result[result["arm"] == "copy"]
        np.testing.assert_allclose(copy["predicted"].iloc[1:], copy["actual"].iloc[:-1])


class Jobs(unittest.TestCase):
    def test_every_job_is_done_once_when_workers_are_replaced(self):
        jobs = [(n, 2) for n in range(50)]
        printed = io.StringIO()
        with mock.patch.object(rv, "JOBS_PER_WORKER", 10), mock.patch.dict(os.environ), \
                contextlib.redirect_stdout(printed):
            results = rv.run_jobs(pow, jobs, 2, None, ())
        self.assertEqual(sorted(results), [n ** 2 for n in range(50)])
        lines = printed.getvalue().splitlines()
        self.assertIn("  0%  0/50", lines[0])
        self.assertIn("100%  50/50", lines[-1])

    def test_a_failed_job_is_reported(self):
        with mock.patch.dict(os.environ), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ZeroDivisionError):
                rv.run_jobs(divmod, [(1, 1), (1, 0)], 1, None, ())


def fake_results(**sizes):
    """Results whose errors have roughly the given size per arm."""
    rng = np.random.default_rng(0)
    days = pd.date_range("2019-01-01", periods=600)
    frames = []
    for arm in [*rv.ARMS, *rv.SIMPLE]:
        for seed in ((1, 2, 3) if arm in rv.ARMS else (0,)):
            frames.append(pd.DataFrame({
                "arm": arm, "period": np.arange(600) // 100, "seed": seed, "epochs": 9,
                "date": days.strftime("%Y-%m-%d"), "actual": 0.0,
                "predicted": sizes.get(arm, 0.5) + rng.normal(0, 0.05, 600),
            }))
    return pd.concat(frames, ignore_index=True)


class Rule(unittest.TestCase):
    def verdict(self, **sizes):
        s = rv.summarise(fake_results(**sizes))
        return s["structure_helps"], s["beats_simple"]

    def test_clear_gain_over_everything(self):
        self.assertEqual(self.verdict(quaternion=0.4), (True, True))

    def test_beating_only_one_control_fails(self):
        self.assertFalse(self.verdict(quaternion=0.4, real=0.3)[0])
        self.assertFalse(self.verdict(quaternion=0.4, regrouped=0.3)[0])

    def test_no_real_difference_fails(self):
        self.assertEqual(self.verdict(), (False, False))

    def test_beating_the_controls_but_not_the_simple_fit(self):
        self.assertEqual(self.verdict(quaternion=0.4, har=0.3), (True, False))


if __name__ == "__main__":
    unittest.main()
