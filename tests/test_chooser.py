"""
Offline tests for the pool of values, the model that chooses four, and its test.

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

import chooser_verdict as cv
import feature_pool as fp
import price_bounds
import sentiment_qnn
from test_range_verdict import make_candles


def make_sources(n=300, covered=170):
    """Synthetic candles, news, markets (no weekends) and funding."""
    rng = np.random.default_rng(3)
    candles = make_candles(n)
    days = candles.index
    news = pd.DataFrame(rng.random((covered, 2)), index=days[-covered:],
                        columns=["sentiment_mean", "sentiment_disagreement"])
    markets = pd.DataFrame(np.exp(rng.normal(0, 0.1, (n, 4))), index=days, columns=list(fp.MARKETS))
    return candles, news, markets[days.dayofweek < 5], pd.Series(rng.normal(0, 1e-4, n), index=days)


def scramble_from(sources, day):
    """Copies whose rows from *day* on are reversed and tripled."""
    changed = [x.copy() for x in sources]
    for x in changed:
        x.loc[day:] = x.loc[day:].to_numpy()[::-1] * 3
    return changed


def pool_from(sources):
    with mock.patch.object(price_bounds, "MIN_HISTORY", 60):
        return fp.build_pool(*sources)


class Pool(unittest.TestCase):
    def test_forty_complete_columns(self):
        pool = pool_from(make_sources())
        self.assertEqual(pool.shape, (170, 40))
        self.assertTrue(np.isfinite(pool.to_numpy()).all())
        self.assertTrue(pool.columns.is_unique)

    def test_no_column_uses_later_days(self):
        sources = make_sources()
        cut = sources[0].index[250]
        before = slice(None, cut - pd.Timedelta(days=1))
        a, b = pool_from(sources), pool_from(scramble_from(sources, cut))
        pd.testing.assert_frame_equal(a.loc[before], b.loc[before])
        same = [c for c in a if np.allclose(a.loc[cut:, c], b.loc[cut:, c])]
        # Everything else must react, or the check above would prove nothing.
        self.assertEqual(sorted(same), ["weekday_cos", "weekday_sin"])

    def test_weekends_carry_fridays_markets_forward(self):
        pool = pool_from(make_sources())
        self.assertTrue((pool.loc[pool.index.dayofweek >= 5, "nasdaq_change"] == 0).all())
        saturday, friday = pool.index[pool.index.dayofweek == 5][1], pool.index[pool.index.dayofweek == 4]
        self.assertEqual(pool.loc[saturday, "vix"], pool.loc[friday[friday < saturday][-1], "vix"])

    def test_midnight_funding_stays_on_its_own_day(self):
        times = pd.Series(pd.to_datetime(
            ["2024-01-01 23:59:59.998", "2024-01-02 08:00:00.003", "2024-01-02 16:00:00.000", "2024-01-03 00:00:00.001"]))
        result = fp.daily_funding(times, pd.Series([1.0, 2.0, 4.0, 8.0]))
        self.assertEqual(result.to_dict(), {pd.Timestamp("2024-01-02"): 7.0, pd.Timestamp("2024-01-03"): 8.0})

    def test_missing_values_are_refused(self):
        candles, news, markets, funding = make_sources()
        with self.assertRaisesRegex(ValueError, "funding_1d"):
            pool_from((candles, news, markets, funding.iloc[:-5]))


class Choosing(unittest.TestCase):
    def test_finds_the_values_that_matter(self):
        import tensorflow as tf
        from feature_chooser import choose

        tf.keras.utils.set_random_seed(0)
        rng = np.random.default_rng(0)
        x = rng.normal(size=(1200, 5, 40)).astype("float32")
        matter = [3, 11, 17, 29]
        y = x[:, -1, matter].sum(axis=1) / 2 + rng.normal(0, 0.5, 1200)
        self.assertEqual(sorted(choose(x, y, binary=False, units=8)), matter)

    def test_never_picks_the_same_value_twice(self):
        from feature_chooser import Chooser

        layer = Chooser()
        layer.build((None, 5, 6))
        layer.preference.assign(np.tile([0, 5, 1, 2, 0, 3], (4, 1)))
        self.assertEqual(layer.choice(), [1, 5, 3, 2])


class Runs(unittest.TestCase):
    STARTS = ["2024-08-20", "2024-09-20"]

    def run_one(self, target, sources):
        import feature_chooser

        candles, pool = sources[0], pool_from(sources)
        with mock.patch.multiple(sentiment_qnn, SEQUENCE_LENGTH=4, MAX_EPOCHS=2), \
                mock.patch.object(feature_chooser, "CHOOSING_EPOCHS", 2), \
                mock.patch.multiple(cv, _candles=candles, _pool=pool, PERIOD_STARTS=self.STARTS, END="2024-10-15"):
            train, test = cv.split_rows(target, 0)
            self.assertLess(train[-1] + cv.HORIZONS[target], test[0])
            return cv.run_one(target, 0, 1)

    def check(self, target):
        """Real training; changing later days must change neither choice nor forecast."""
        sources = make_sources()
        a, b = (self.run_one(target, s) for s in (sources, scramble_from(sources, "2024-09-01")))
        self.assertEqual((a["date"].min(), a["date"].max()), (self.STARTS[0], "2024-09-19"))
        self.assertEqual(set(a["arm"]), {*cv.ARMS, "simple"})
        self.assertTrue(np.isfinite(a["predicted"]).all())
        self.assertEqual(a["inputs"].tolist(), b["inputs"].tolist())
        before = (a["date"] < "2024-09-01").to_numpy()
        np.testing.assert_array_equal(a["predicted"][before], b["predicted"][before])
        inputs = a.groupby("arm")["inputs"].first().str.split("|")
        self.assertEqual(len(set(inputs["chosen"])), 4)
        self.assertEqual(inputs["chosen"], inputs["lstm"])

    def test_direction(self):
        self.check("direction")

    def test_range(self):
        self.check("range")

    def test_outcomes_match_the_prices(self):
        sources = make_sources()
        candles, pool = sources[0], pool_from(sources)
        with mock.patch.multiple(cv, _candles=candles, _pool=pool):
            direction, ranges = cv.outcomes("direction"), cv.outcomes("range")
        t = candles.index.get_loc(pool.index[50])
        self.assertEqual(direction[50], float(candles["Close"].iloc[t + 5] > candles["Close"].iloc[t]))
        self.assertAlmostEqual(np.exp(np.exp(ranges[50])), candles["High"].iloc[t + 1] / candles["Low"].iloc[t + 1])
        self.assertTrue(np.isnan(direction[-1]))


class Rule(unittest.TestCase):
    def verdict(self, **sizes):
        rng = np.random.default_rng(0)
        days = pd.date_range("2022-02-01", periods=600).strftime("%Y-%m-%d")
        results = pd.concat([pd.DataFrame({
            "target": "range", "arm": arm, "period": np.arange(600) // 100, "seed": seed, "date": days,
            "actual": 0.0, "predicted": sizes.get(arm, 0.5) + rng.normal(0, 0.05, 600), "inputs": "a|b|c|d",
        }) for arm in (*cv.ARMS, "simple") for seed in (1, 2, 3)], ignore_index=True)
        s = cv.summarise(results)["range"]
        return s["choosing_helps"], s["useful"]

    def test_verdicts(self):
        self.assertEqual(self.verdict(), (False, False))
        self.assertEqual(self.verdict(chosen=0.4), (True, True))
        self.assertEqual(self.verdict(chosen=0.4, simple=0.3), (True, False))


if __name__ == "__main__":
    unittest.main()
