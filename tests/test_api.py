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

import api
import config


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
