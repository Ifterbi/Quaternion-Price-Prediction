"""
Offline tests for the log of panic drops.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import long_patterns as lp
import panic_log as pl
from test_long_patterns import random_close

DAY = pd.Timedelta(days=1)


def closing(seed=0, days=4000):
    """Made-up prices from 2024 on, so most of them are after the start."""
    close = random_close(days, seed)
    close.index = pd.date_range("2024-01-01", periods=days)
    return close


class Rule(unittest.TestCase):
    def test_the_rule_is_still_the_one_that_was_fixed(self):
        self.assertEqual(
            (str(pl.STARTS.date()), len(pl.COINS), pl.SPREAD_DAYS, pl.USUAL_DAYS, pl.JUMP, pl.BAND, pl.APART, pl.WAIT,
             pl.LATER, pl.MOMENTS_NEEDED),
            ("2026-12-31", 17, 20, 365, 1.5, 2.0, 30, 180, [30, 90, 180], 10),
            "Changing the rule restarts the test: the log so far would no longer count.")

    def test_same_days_as_the_pattern_search(self):
        events = [[lp.EVENTS.index("price below lower Bollinger band"), lp.EVENTS.index("volatility jumps (1.5x usual)")]]
        found = 0
        for seed in range(4):
            close = closing(seed)
            fired = lp.find_events(close)
            theirs = fired.index[lp.find_complete(fired.to_numpy(), np.array(events), 30)[:, 0]]
            ours = pl.find_signals(close)
            ours = ours[ours > fired.index[0] + 30 * DAY]
            self.assertEqual(list(ours), list(theirs[theirs > fired.index[0] + 30 * DAY]))
            found += len(ours)
        self.assertGreater(found, 10)

    def test_later_prices_change_no_earlier_signal(self):
        close = closing()
        cut = close.index[2500]
        a, b = pl.find_signals(close), pl.find_signals(close[:cut])
        self.assertEqual(list(a[a <= cut]), list(b))


class Prices(unittest.TestCase):
    def test_today_and_days_after_a_recent_hole_are_left_out(self):
        close = pd.Series(1.0, index=pd.date_range("2027-01-01", "2027-03-10"))
        today = pd.Timestamp("2027-03-10")
        self.assertEqual(pl.finished(close, today).index[-1], pd.Timestamp("2027-03-09"))
        holed = close.drop(pd.Timestamp("2027-03-07"))
        self.assertEqual(pl.finished(holed, today).index[-1], pd.Timestamp("2027-03-06"))


class Log(unittest.TestCase):
    def setUp(self):
        self.closes = {"A-USD": closing(0), "B-USD": closing(1)}
        self.empty = pl._table([])

    def until(self, date):
        return {c: x[x.index < date] for c, x in self.closes.items()}

    def test_running_often_or_once_gives_the_same_log(self):
        dates = pd.date_range("2027-01-05", "2032-01-05", freq="45D")
        often = self.empty
        for date in dates:
            before = often
            often = pl.update(often, self.until(date), date)
            # Nothing that was logged has changed.
            kept = often.merge(before[["coin", "signal_date"]])
            pd.testing.assert_frame_equal(kept[pl.COLUMNS[:5]], before[pl.COLUMNS[:5]], check_dtype=False)
        once = pl.update(self.empty, self.until(dates[-1]), dates[-1])
        self.assertGreater(len(once), 5)
        drop = ["recorded_on"]
        pd.testing.assert_frame_equal(often.drop(columns=drop), once.drop(columns=drop), check_dtype=False)

    def test_later_prices_are_right_and_wait_until_the_day_is_over(self):
        log = pl.update(self.empty, self.closes, pd.Timestamp("2035-01-01"))
        for _, row in log.iterrows():
            close = self.closes[row["coin"]]
            self.assertEqual(row["price"], close[row["signal_date"]])
            for days in pl.LATER:
                due = row["signal_date"] + days * DAY
                if due in close.index:
                    self.assertEqual(row[f"price_{days}d"], close[due])
        first = log[log["counts"] == "yes"].iloc[0]
        day = first["signal_date"] + 30 * DAY
        early = pl.update(self.empty, self.until(day), day).set_index(["coin", "signal_date"])
        self.assertTrue(np.isnan(early.loc[(first["coin"], first["signal_date"]), "price_30d"]))

    def test_signals_are_spaced_and_only_new_ones_count(self):
        log = pl.update(self.empty, self.closes, pd.Timestamp("2035-01-01"))
        self.assertTrue(((log["signal_date"] >= pl.STARTS) == (log["counts"] == "yes")).all())
        for _, mine in log.groupby("coin"):
            self.assertTrue((mine["signal_date"].diff().dropna() >= 180 * DAY).all())

    def test_file_comes_back_the_same_and_a_strange_one_is_left_alone(self):
        log = pl.update(self.empty, self.until("2029-01-01"), pd.Timestamp("2029-01-01"))
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "log.csv")
            pl.write(self.empty, path)
            pl.show(pl.update(pl.read(path), {}, pd.Timestamp("2027-01-01")), {})  # An empty log must not crash.
            pl.write(log, path)
            pd.testing.assert_frame_equal(pl.read(path), log, check_dtype=False, check_exact=True)
            prices = np.random.default_rng(0).lognormal(0, 5, 2000)
            many = pl._table([{**log.iloc[0].to_dict(), "price": p} for p in prices])
            pl.write(many, path)
            self.assertEqual(pl.read(path)["price"].tolist(), prices.tolist())  # To the last digit.
            pd.DataFrame({"x": [1]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                pl.read(path)


class Verdict(unittest.TestCase):
    def make(self, count, gain):
        """Signals at uneven gaps, each followed by a rise of *gain* (log) over 180 days."""
        gaps = np.random.default_rng(1).integers(180, 420, count)
        self.dates = [pl.STARTS + int(g) * DAY for g in np.cumsum(gaps) - gaps[0]]
        days = pd.date_range("2026-01-01", self.dates[-1] + 400 * DAY)
        moves = np.random.default_rng(0).normal(0, 0.004, len(days))
        for date in self.dates:
            at = days.get_loc(date)
            moves[at + 1:at + 181] += gain / 180
        close = pd.Series(np.exp(np.cumsum(moves)), index=days)
        return pl._table([{"coin": "A-USD", "signal_date": d, "price": close[d], "counts": "yes", "recorded_on": d}
                          for d in self.dates]), {"A-USD": close}

    def test_waits_for_ten_moments(self):
        self.assertEqual(pl.judge(*self.make(9, 0.5)), {"done": False, "complete": 9})
        self.assertTrue(pl.judge(*self.make(10, 0.5))["done"])
        self.assertEqual(pl.judge(pl._table([]), {}), {"done": False, "complete": 0})

    def test_finds_a_real_gain_and_no_gain(self):
        real, none = pl.judge(*self.make(10, 0.5)), pl.judge(*self.make(10, 0.0))
        self.assertTrue(real["works"], real)
        self.assertFalse(none["works"], none)

    def test_gap_matches_a_direct_calculation(self):
        log, closes = self.make(10, 0.5)
        value = np.log(closes["A-USD"])
        days = pd.date_range(pl.STARTS, self.dates[-1] + 179 * DAY)
        move = pd.Series([value[d + 180 * DAY] - value[d] for d in days], index=days)
        expected = np.expm1(move[self.dates].mean() - move.mean()) * 100
        self.assertAlmostEqual(pl.judge(log, closes)["gap_%"], expected)

    def test_the_verdict_does_not_change_later(self):
        log, closes = self.make(13, 0.5)
        early = {c: x[:self.dates[9] + 360 * DAY] for c, x in closes.items()}
        self.assertEqual(pl.judge(log[log["signal_date"] <= self.dates[9] + 360 * DAY], early), pl.judge(log, closes))

    def test_a_dead_coin_does_not_block_it_but_a_missing_one_waits(self):
        log, closes = self.make(10, 0.5)
        dead = {**closes, "B-USD": closes["A-USD"][:"2028-01-01"]}
        self.assertTrue(pl.judge(log, dead)["done"])
        self.assertFalse(pl.judge(log, {"B-USD": closes["A-USD"]})["done"])


if __name__ == "__main__":
    unittest.main()
