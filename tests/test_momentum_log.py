"""
Offline tests for the log of momentum signals.

Run from the project root:
    python -m unittest discover tests
"""

import contextlib
import io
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
import momentum_log as ml
import momentum_sizing as ms
from test_anomaly_range import candles_after

DAY = pd.Timedelta(days=1)
FROZEN = ml.load_frozen()
# Direction, unusual, size and signal on four made-up days, written down on 31 December 2026.
PINNED = [[-0.24997665, 0.38764057, 1.01159298, -0.12643731], [0.03131055, 0.29529305, 1.02606019, 0.01606325],
          [-0.33441115, 0.96790812, 0.98644912, -0.16493979], [0.28424417, 0.14502446, 1.03226582, 0.14670777]]


def prices(seed=0, start="2017-11-09", end="2028-06-30"):
    days = pd.date_range(start, end)
    rng = np.random.default_rng(seed)
    candles = candles_after(rng.random(len(days)), seed, 1.0).set_axis(days)
    return candles.assign(Volume=np.exp(rng.normal(0, 0.3, len(days))))


def made_up_log(skill, seed=0, end=ml.ENDS):
    """Seven coins whose positions, held for weeks, do or don't line up with the prices."""
    days, rows = pd.date_range(ml.STARTS, end), []
    for i, coin in enumerate(ml.COINS):
        rng = np.random.default_rng(100 * seed + i)
        position = np.repeat(rng.choice([-1, 0, 1], len(days) // 20 + 1), 20)[:len(days)]
        move = rng.normal(0, 0.03, len(days)) + skill * position
        close = 100 * np.exp(np.r_[0, np.cumsum(move[:-1])])
        rows.append(pd.DataFrame({"date": days, "coin": coin, "close": close, "position": position, "counts": "yes",
                                  "signal": position * 0.5, "recorded_on": days + DAY}))
    return ml._table(pd.concat(rows))


class Rule(unittest.TestCase):
    def test_the_rule_is_still_the_one_that_was_fixed(self):
        self.assertEqual(
            (str(ml.STARTS.date()), str(ml.ENDS.date()), ml.COINS, ml.LEVEL, ml.HOLD, ml.COST, ml.MONTHS, ml.YEAR,
             ml.USUAL, ml.MIN_HISTORY, ml.BEND, ml.LIMIT, ml.SCALE_LIMIT, ml.SEEDS, ml.LAYERS, ml.TOO_NEAR),
            ("2026-12-31", "2031-12-31", ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD"],
             0.3, 5, 0.001, [1, 3, 12], 365, 60, 365, 0.9, 5.0, 10.0, [1, 2, 3, 4], 6, 20),
            "Changing the rule restarts the test: the log so far would no longer count.")

    def test_it_still_gives_the_same_signals(self):
        """On made-up prices, against figures written down when the rule was fixed."""
        found = ml.find_signals(prices(3), "ETH-USD", FROZEN).loc[["2020-03-01", "2024-06-01", "2027-02-01", "2028-06-30"]]
        np.testing.assert_allclose(found[["direction", "unusual", "size", "signal"]].to_numpy(), PINNED, atol=1e-6)

    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "rule.npz")
            np.savez(path, **{**FROZEN, "1_mean": FROZEN["1_mean"] + 0.001})
            with self.assertRaisesRegex(ValueError, "was changed"):
                ml.load_frozen(path)

    def test_same_parts_as_the_tested_rule(self):
        candles = prices(1)
        pd.testing.assert_frame_equal(ml.day_values(candles), ao.compute_features(candles))
        unusual = pd.Series(np.random.default_rng(0).random(len(candles)), index=candles.index)
        with mock.patch.object(ml, "how_unusual", return_value=unusual):
            ours = ml.find_signals(candles, "BTC-USD", FROZEN)
        theirs = ms.signals(candles, unusual)
        for a, b in (("direction", "direction"), ("size", "size"), ("expected_move_%", "move"), ("signal", "sized")):
            np.testing.assert_allclose(ours[a], theirs[b], atol=1e-9)
        np.testing.assert_array_equal(ml.hold(ours["signal"]), ao.trade(theirs["sized"].to_numpy()))

    def test_the_networks_match_keras(self):
        model, _ = ao.build_autoencoder(14)
        dense, norm = 0, 0
        for layer in model.layers:
            shapes = len(layer.get_weights())
            if shapes == 2:
                layer.set_weights([FROZEN[f"1_dense{dense}_w"], FROZEN[f"1_dense{dense}_b"]])
                dense += 1
            elif shapes == 4:
                layer.set_weights([FROZEN[f"1_norm{dense - 1}_{k}"] for k in ("gamma", "beta", "mean", "var")])
                norm += 1
        self.assertEqual((dense, norm), (6, 4))
        x = np.random.default_rng(0).normal(size=(50, 14)).astype("float32")
        np.testing.assert_allclose(ml.redraw(FROZEN, 1, x), model.predict(x, verbose=0), atol=1e-4)

    def test_later_prices_change_no_earlier_signal(self):
        candles = prices(2)
        cut = pd.Timestamp("2027-06-01")
        a, b = (ml.find_signals(c, "BTC-USD", FROZEN) for c in (candles, candles[:cut]))
        pd.testing.assert_frame_equal(a[:cut], b)


class Log(unittest.TestCase):
    def setUp(self):
        self.candles = {c: prices(i, end="2027-04-30") for i, c in enumerate(ml.COINS[:2])}
        self.empty = ml._table([])

    def until(self, date):
        return {c: x[x.index < date] for c, x in self.candles.items()}

    def test_running_often_or_once_gives_the_same_log(self):
        often = self.empty
        for date in pd.date_range("2026-12-28", "2027-05-01", freq="31D").append(pd.DatetimeIndex(["2027-05-01"])):
            before = often
            often = ml.update(often, self.until(date), date, FROZEN)
            if len(before):
                pd.testing.assert_frame_equal(often.iloc[:len(before)], before, check_dtype=False)
        once = ml.update(self.empty, self.until("2027-05-01"), pd.Timestamp("2027-05-01"), FROZEN)
        self.assertEqual(len(once), 2 * (4 + 1 + 120))
        pd.testing.assert_frame_equal(often.drop(columns="recorded_on"), once.drop(columns="recorded_on"), check_dtype=False)
        self.assertTrue(((once["date"] >= ml.STARTS) == (once["counts"] == "yes")).all())

    def test_revised_prices_do_not_change_what_was_logged(self):
        first = ml.update(self.empty, self.until("2027-02-01"), pd.Timestamp("2027-02-01"), FROZEN)
        revised = {c: x * 1.01 for c, x in self.candles.items()}
        later = ml.update(first, revised, pd.Timestamp("2027-05-01"), FROZEN)
        pd.testing.assert_frame_equal(later.iloc[:len(first)], first, check_dtype=False)

    def test_file_comes_back_the_same_and_a_strange_one_is_left_alone(self):
        log = ml.update(self.empty, self.candles, pd.Timestamp("2027-05-01"), FROZEN)
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()):
            path = os.path.join(folder, "log.csv")
            ml.write(log, path)
            pd.testing.assert_frame_equal(ml.read(path), log, check_dtype=False, check_exact=True)
            ml.show(log)
            ml.show(self.empty)
            ml.show(log[log["counts"] == "no"])  # Before anything counts.
            pd.DataFrame({"x": [1]}).to_csv(path, index=False)
            with self.assertRaises(ValueError):
                ml.read(path)

    def test_trades(self):
        position = [0, 1, 1, 0, -1, -1]
        days = pd.date_range("2027-01-01", periods=6)
        log = ml._table(pd.DataFrame({"date": days, "coin": "BTC-USD", "close": [10, 10, 11, 12, 20, 25.0],
                                      "position": position, "counts": "yes"}))
        made = ml.trades(log)
        self.assertEqual(made["signal"].tolist(), ["buy", "sell"])
        self.assertEqual(made["closed"].tolist(), [days[3].date(), "open"])
        np.testing.assert_allclose(made["price_since_%"], [20, 25])
        self.assertEqual(made["right"].tolist(), [True, False])


class Verdict(unittest.TestCase):
    def test_waits_for_the_end_and_for_missing_coins(self):
        log = made_up_log(0.01)
        self.assertFalse(ml.judge(log[log["date"] < ml.ENDS])["done"])
        self.assertFalse(ml.judge(log, ["BTC-USD (no prices)"])["done"])
        self.assertFalse(ml.judge(log[log["coin"] != "BTC-USD"])["done"])
        self.assertFalse(ml.judge(ml._table([]))["done"])
        self.assertTrue(ml.judge(log)["done"])
        dead = log[(log["coin"] != "ADA-USD") | (log["date"] < "2029-01-01")]
        self.assertTrue(ml.judge(dead)["done"])

    def test_tells_skill_from_luck(self):
        self.assertTrue(ml.judge(made_up_log(0.005))["works"])
        passed = sum(ml.judge(made_up_log(0.0, seed))["works"] for seed in range(1, 41))
        self.assertLessEqual(passed, 6)

    def test_the_verdict_does_not_change_later(self):
        log = made_up_log(0.002, end=ml.ENDS + 200 * DAY)
        self.assertEqual(ml.judge(log), ml.judge(log[log["date"] <= ml.ENDS]))

    def test_luck_matches_sliding_by_hand(self):
        log = made_up_log(0.001)
        r = ml.results(log)
        n = len(r["held"])
        self.assertEqual(n, (ml.ENDS - ml.STARTS).days)
        sums = np.array([(np.roll(r["held"], s, axis=0) * r["move"]).sum() for s in range(n)])
        self.assertAlmostEqual(ml.judge(log)["luck"], (sums[n // 20:n - n // 20] >= sums[0]).mean())

    def test_a_sell_goes_to_cash_and_costs_are_paid(self):
        days = pd.date_range(ml.STARTS, periods=4)
        log = ml._table(pd.DataFrame({"date": days, "coin": "BTC-USD", "close": [100, 110, 55, 55.0],
                                      "position": [1, -1, -1, 0], "counts": "yes"}))
        r = ml.results(log)
        self.assertAlmostEqual(r["rule"]["return_%"], ((1.1 - ml.COST) * (1 - ml.COST) - 1) * 100)
        self.assertAlmostEqual(r["holding"]["return_%"], -45)


if __name__ == "__main__":
    unittest.main()
