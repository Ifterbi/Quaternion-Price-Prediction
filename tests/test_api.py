"""
Offline tests for the web API.  Price downloads are replaced by a stand-in.

Run from the project root:
    python -m unittest discover tests
"""

import asyncio
import json
import os
import sys
import tempfile
import time
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import pandas as pd

import api
import config
from price_bounds import forecast_bounds
from risk_plan import likely_range
from test_range_verdict import make_candles


class Prices(unittest.TestCase):
    def test_requested_ticker_never_falls_back_to_another_asset(self):
        with mock.patch.object(api, "fetch_bitcoin_data", side_effect=ValueError) as fetch:
            reply = asyncio.run(api.get_prediction_data(models=[], oscillator=None, ticker="NOPE"))
        self.assertEqual(reply.status_code, 404)
        self.assertEqual(json.loads(reply.body), {"error": "No price history found for NOPE."})
        self.assertEqual(fetch.call_args.kwargs["ticker_fallback"], "NOPE")

    def test_configured_ticker_keeps_its_fallback(self):
        with mock.patch.object(api, "fetch_bitcoin_data") as fetch, mock.patch.object(api, "get_ohlcv"):
            api._fetch_prices()
        self.assertEqual(fetch.call_args.kwargs["ticker_primary"], config.TICKER_PRIMARY)
        self.assertEqual(fetch.call_args.kwargs["ticker_fallback"], config.TICKER_FALLBACK)


class PriceBands(unittest.TestCase):
    """The expected high and low sent with the price chart."""

    def bands(self, days=900, start="2023-01-01"):
        candles = make_candles(days)
        candles.index = pd.date_range(start, periods=days)
        return candles, candles.index[-200:], api._price_bands(candles, candles.index[-200:])

    def test_one_value_per_charted_day_forecast_the_day_before(self):
        candles, index, bands = self.bands()
        made = forecast_bounds(candles, weekday=True)
        for side in ("high", "low"):
            self.assertEqual(len(bands[side]), 200)
            self.assertIsNone(bands[side][0])  # Too little history yet.
            self.assertAlmostEqual(bands[side][100], made[side].iloc[-101], places=3)

    def test_markers_match_the_prices(self):
        candles, index, bands = self.bands()
        close = candles["Close"].iloc[-200:].to_numpy()
        self.assertTrue(bands["above"] and bands["below"])
        for i in bands["above"]:
            self.assertGreater(close[i], bands["high"][i])
        for i in bands["below"]:
            self.assertLess(close[i], bands["low"][i])

    def test_an_unfinished_day_has_a_band_but_no_marker(self):
        _, index, bands = self.bands()
        day = bands["below"][-1]
        with mock.patch.object(api.pd.Timestamp, "now", return_value=index[day].tz_localize("UTC") + pd.Timedelta(hours=9)):
            _, _, live = self.bands()
        self.assertNotIn(day, live["below"])
        self.assertEqual(live["below"], bands["below"][:-1])
        self.assertIsNotNone(live["low"][day])

    def test_no_bands_without_enough_history(self):
        self.assertIsNone(self.bands(days=500)[2])


class Rules(unittest.TestCase):
    """The trading rules sent to the Rules page."""

    def reply(self, days, start="2023-01-01"):
        candles = make_candles(days)
        candles.index = pd.date_range(start, periods=days)
        with mock.patch.object(api, "_fetch_prices", return_value=candles):
            return candles, asyncio.run(api.get_rules("BTC-USD"))

    def test_every_rule_covers_every_charted_day(self):
        candles, body = self.reply(700)
        days = len(body["dates"])
        self.assertEqual(body["dates"][-1], str(candles.index[-1].date()))
        self.assertEqual([r["key"] for r in body["rules"]], [r.key for r in api.RULES])
        for r in body["rules"]:
            self.assertEqual({days}, {len(r["positions"]), *(len(line["prices"]) for line in r["lines"])})
            self.assertTrue(set(r["positions"]) <= {-1, 0, 1})
        json.dumps(body, allow_nan=False)

    def test_holding_figures_match_the_prices(self):
        candles, body = self.reply(700)
        close = candles["Close"].iloc[-len(body["dates"]):]
        growth = (close.iloc[-1] / close.iloc[0] * 0.999) ** (365 / (len(close) - 1)) - 1
        self.assertAlmostEqual(body["holding"]["yearly_return"], growth * 100, delta=0.1)

    def test_an_unfinished_day_is_left_out(self):
        today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
        _, body = self.reply(700, start=today - pd.Timedelta(days=699))
        self.assertEqual(body["dates"][-1], str((today - pd.Timedelta(days=1)).date()))

    def test_too_little_history_is_explained(self):
        _, reply = self.reply(300)
        self.assertEqual(reply.status_code, 409)
        self.assertIn("over a year", json.loads(reply.body)["error"])


class RulesOscillator(unittest.TestCase):
    """The biquaternion oscillator sent to the Signals page."""

    def test_trades_and_results_follow_the_oscillator(self):
        candles = make_candles(300)
        candles.index = pd.date_range("2023-01-01", periods=300)
        oscillator = pd.Series([0.5] * 50 + [0.0] * 20 + [-0.5] * 30, index=candles.index[-100:])
        with mock.patch.object(api, "_fetch_prices", return_value=candles), \
                mock.patch.object(api, "live_oscillator", return_value=oscillator):
            body = api.get_rules_oscillator("BTC-USD")
        json.dumps(body, allow_nan=False)
        self.assertEqual(body["positions"], [1] * 70 + [-1] * 30)
        self.assertEqual({len(body[k]) for k in ("dates", "actual_prices", "positions")}, {100})
        self.assertEqual([body["results"][k]["trades"] for k in ("both", "long", "hold")], [2, 1, 1])

    def test_an_asset_it_was_not_trained_for_is_explained(self):
        with mock.patch.object(api, "_fetch_prices", return_value=make_candles(300)):
            reply = api.get_rules_oscillator("AAPL")
        self.assertEqual(reply.status_code, 409)
        self.assertIn("only trained for", json.loads(reply.body)["error"])


class AnomalyOscillator(unittest.TestCase):
    """The anomaly oscillator sent to the Signals page."""

    def test_trades_close_after_five_quiet_days(self):
        candles = make_candles(300)
        candles.index = pd.date_range("2023-01-01", periods=300)
        signals = pd.DataFrame({"sized": [0.5] + [0.0] * 9, "anomaly": 0.25, "move": 4.0, "size": 1.1},
                               index=candles.index[-10:])
        with mock.patch.object(api, "_fetch_prices", return_value=candles), \
                mock.patch.object(api.momentum_sizing, "live_signals", return_value=signals):
            body = api.get_anomaly_oscillator("ETH-USD")
        json.dumps(body, allow_nan=False)
        self.assertEqual(body["positions"], [1] * 5 + [0] * 5)
        self.assertEqual(body["anomaly"], [25.0] * 10)
        self.assertEqual((body["expected_move"], body["against_usual"]), ([4.0] * 10, [1.1] * 10))
        self.assertEqual(len(body["dates"]), 10)

    def test_an_asset_it_was_not_trained_for_is_explained(self):
        with mock.patch.object(api, "_fetch_prices", return_value=make_candles(300)):
            reply = api.get_anomaly_oscillator("AAPL")
        self.assertEqual(reply.status_code, 409)
        self.assertIn("only trained for", json.loads(reply.body)["error"])


class Risk(unittest.TestCase):
    """The likely range and trend rule sent to the Risk page."""

    def reply(self, days):
        candles = make_candles(days)
        candles.index = pd.date_range("2022-01-01", periods=days)  # All in the past.
        with mock.patch.object(api, "_fetch_prices", return_value=candles):
            return candles, api.get_risk("BTC-USD")

    def test_ranges_belong_to_the_right_days(self):
        candles, body = self.reply(1100)
        json.dumps(body, allow_nan=False)
        edges = likely_range(candles)
        self.assertEqual(body["dates"][-1], str(candles.index[-1].date()))
        self.assertAlmostEqual(body["ahead"]["day"]["high"], edges["high"].iloc[-1], places=3)
        self.assertAlmostEqual(body["range"]["high"][-1], edges["high"].iloc[-2], places=3)
        lengths = {len(x) for x in (body["dates"], body["average"], body["positions"], *body["range"].values())}
        self.assertEqual(len(lengths), 1)
        for held, price, average in zip(body["positions"], body["actual_prices"], body["average"]):
            self.assertEqual(held, int(price > average))

    def test_too_little_history_is_explained(self):
        _, reply = self.reply(600)
        self.assertEqual(reply.status_code, 409)


class TrainingTicker(unittest.TestCase):
    def fetched_ticker(self, start):
        """The ticker a training run downloads; the run then stops early."""
        stop = api.UnknownTicker("stop here")
        state = dict(api.TRAINING_STATE, is_training=False)
        with mock.patch.object(api, "TRAINING_STATE", state), \
                mock.patch.object(api, "_fetch_prices", side_effect=stop) as fetch, \
                mock.patch.object(api.logger, "exception"):
            start()
            for _ in range(200):
                if state["error"]:
                    break
                time.sleep(0.01)
            self.assertEqual(state["error"], "stop here")
            self.assertFalse(state["is_training"])
        return fetch.call_args.args[0]

    def test_new_model_trains_on_the_requested_ticker(self):
        self.assertEqual(self.fetched_ticker(lambda: asyncio.run(api.start_training(
            epochs=1, oscillator_epochs=1, model_name="x", model_type="lstm",
            oscillator_type="residual", ticker="AAPL"))), "AAPL")

    def test_oscillator_trains_on_the_requested_ticker(self):
        tasks = api.BackgroundTasks()

        def start():
            asyncio.run(api.start_oscillator_training(
                epochs=1, primary_model_name="x.keras", oscillator_type="residual",
                ticker="AAPL", background_tasks=tasks))
            asyncio.run(tasks())

        self.assertEqual(self.fetched_ticker(start), "AAPL")


class Frontend(unittest.TestCase):
    def test_serves_build_files_and_nothing_outside_the_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            build = os.path.join(tmp, "dist")
            os.makedirs(os.path.join(build, "fonts"))
            for name, text in (("dist/index.html", "PAGE"), ("dist/fonts/a.woff2", "FONT"), ("secret.txt", "SECRET")):
                with open(os.path.join(tmp, name), "w") as f:
                    f.write(text)

            def get(path):
                return asyncio.run(api.serve_frontend(None, path))

            with mock.patch.object(api, "STATIC_DIR", build):
                self.assertEqual(
                    get("fonts/a.woff2").path, os.path.realpath(os.path.join(build, "fonts", "a.woff2"))
                )
                for path in ("dashboard", "../secret.txt", os.path.join(tmp, "secret.txt"), ""):
                    self.assertEqual(get(path).body, b"PAGE", path)


if __name__ == "__main__":
    unittest.main()
