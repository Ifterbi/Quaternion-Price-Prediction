"""
Offline tests for the models that take the daily sentiment features.

Run from the project root:
    python -m unittest discover tests
"""

import asyncio
import datetime
import json
import os
import sys
import tempfile
import time
import unittest
from contextlib import closing
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import api
import config
import model_factory
import news_fetcher as nf
import sentiment_analyzer as sa
import sentiment_features as sf
from extended_encoder import prepare_extended_training_data
from quaternion_encoder import prepare_training_data
from test_pipeline import make_ohlcv

SEQ = 10


def sentiment_for(df):
    """Distinct value per day and column, so rows can be recognised."""
    values = np.arange(len(df) * 3, dtype=float).reshape(-1, 3)
    return pd.DataFrame(values, index=df.index, columns=sf.SENTIMENT_FEATURES)


def contexts(kind, df, extra):
    """(all context windows, prepared data) for one architecture."""
    if kind == "extended":
        data = prepare_extended_training_data(df, sequence_length=SEQ, extra_context=extra)
        return np.concatenate([data["X_train"][1], data["X_test"][1]]), data
    data = prepare_training_data(df, sequence_length=SEQ, dual_stream=True, extra_context=extra)
    return np.concatenate([data["ctx_X_train"], data["ctx_X_test"]]), data


class Inputs(unittest.TestCase):
    def setUp(self):
        self.df = make_ohlcv()
        self.extra = sentiment_for(self.df)

    def test_window_ends_on_the_day_before_the_predicted_close(self):
        for kind in ("dual", "extended"):
            with self.subTest(kind):
                windows, data = contexts(kind, self.df, self.extra)
                self.assertEqual(windows.shape[-1], 8)
                rows = data["test_target_rows"]
                newest = data["context_scaler"].inverse_transform(windows[-len(rows):, -1])
                np.testing.assert_allclose(newest[:, 5:], self.extra.to_numpy()[rows - 1], rtol=1e-4)

    def test_news_from_the_predicted_day_changes_nothing(self):
        later = self.extra.copy()
        later.iloc[-1] = 1e6
        for kind in ("dual", "extended"):
            with self.subTest(kind):
                a, _ = contexts(kind, self.df, self.extra)
                b, _ = contexts(kind, self.df, later)
                np.testing.assert_array_equal(a, b)

    def test_price_context_is_unchanged_by_sentiment(self):
        for kind in ("dual", "extended"):
            with self.subTest(kind):
                a, _ = contexts(kind, self.df, None)
                b, _ = contexts(kind, self.df, self.extra)
                np.testing.assert_array_equal(a, b[..., :5])

    def test_mismatched_dates_are_refused(self):
        with self.assertRaises(ValueError):
            contexts("dual", self.df, self.extra.iloc[1:])
        with self.assertRaises(ValueError):
            prepare_training_data(self.df, sequence_length=SEQ, extra_context=self.extra)


class Architectures(unittest.TestCase):
    def test_context_size_and_detection(self):
        for kind in ("lstm", "extended_mtl"):
            for sentiment in (False, True):
                with self.subTest(kind, sentiment=sentiment):
                    model = model_factory.build_primary_model(kind, sentiment=sentiment).model
                    self.assertEqual(model.inputs[1].shape[-1], 8 if sentiment else 5)
                    self.assertEqual(model_factory.uses_sentiment(model), sentiment)
        self.assertFalse(model_factory.uses_sentiment(model_factory.build_primary_model("mtl").model))

    def test_extended_mtl_predicts_the_change_from_today(self):
        """So its forecast moves with the price, however far above the training range."""
        predictor = model_factory.build_primary_model("extended_mtl")
        rng = np.random.default_rng(0)
        seq, ctx = rng.random((3, config.SEQUENCE_LENGTH, 4)), rng.random((3, config.SEQUENCE_LENGTH, 5))
        today = rng.random((3, 4))
        np.testing.assert_allclose(predictor.predict([seq, ctx, today]), today, rtol=1e-5)

        layer = predictor.model.get_layer("main_change")
        layer.set_weights([np.ones_like(w) for w in layer.get_weights()])
        change = predictor.predict([seq, ctx, today]) - today
        self.assertGreater(np.abs(change).min(), 0.1)
        np.testing.assert_allclose(predictor.predict([seq, ctx, today + 5]) - today - 5, change, atol=1e-4)

    def test_models_without_context_refuse_sentiment(self):
        with self.assertRaises(ValueError):
            model_factory.build_primary_model("mtl", sentiment=True)
        with mock.patch.object(config, "DUAL_STREAM", False), self.assertRaises(ValueError):
            model_factory.build_primary_model("lstm", sentiment=True)


class WithStoredNews(unittest.TestCase):
    """Real endpoints on synthetic candles; the news stops before the prices do."""

    @classmethod
    def setUpClass(cls):
        cls.df = make_ohlcv(n=260)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.db = os.path.join(tmp.name, "news.db")
        hours = pd.date_range("2023-12-20T12:00", "2024-07-20T12:00", freq="D", tz="UTC")
        raw = pd.DataFrame({
            "published_at": hours, "source": "s", "url": None,
            "title": [f"Bitcoin headline {i}" for i in range(len(hours))],
        })
        with closing(nf.connect(cls.db)) as conn:
            nf.save_headlines(conn, nf.clean_headlines(raw))
            sa.load_scores(conn)  # Creates the table.
            conn.executemany(
                "INSERT INTO sentiment_scores VALUES (?, ?, ?, ?, 'high', 'high', '')",
                [(t, sa.SENTIMENT_MODEL, sa.PROMPT_VERSION, (i % 5 - 2) / 2)
                 for i, t in enumerate(raw["title"])],
            )
            conn.commit()
        candles, for_day = sf.news_candles, sf.headlines_for_day
        for patcher in (
            mock.patch.object(config, "MODEL_SAVE_DIR", tmp.name),
            mock.patch.object(api, "fetch_bitcoin_data", lambda **kwargs: cls.df),
            mock.patch.object(api, "news_candles", lambda df: candles(df, cls.db)),
            mock.patch.object(api, "headlines_for_day", lambda day: for_day(day, cls.db)),
        ):
            patcher.start()
            cls.addClassCleanup(patcher.stop)
        for kind in ("lstm", "extended_mtl"):
            for sentiment in (False, True):
                model_factory.build_primary_model(kind, sentiment=sentiment).model.save(
                    os.path.join(tmp.name, f"{kind}{'_news' if sentiment else ''}.keras"))

    def call(self, models, ticker=None):
        result = asyncio.run(api.get_prediction_data(models, "none.keras", ticker))
        if isinstance(result, dict):
            json.dumps(result, allow_nan=False)
            return 200, result
        return result.status_code, json.loads(result.body)

    def test_only_fully_covered_days_are_used(self):
        candles, features = sf.news_candles(self.df, self.db)
        self.assertEqual(candles.index[0], self.df.index[0])
        self.assertEqual(str(candles.index[-1].date()), "2024-07-19")
        self.assertTrue((features["has_news"] == 1).all())
        with self.assertRaisesRegex(ValueError, "covers"):
            sf.news_candles(self.df.loc["2024-08-01":], self.db)

    def test_sentiment_models_are_tested_where_the_news_ends(self):
        status, body = self.call(["lstm_news.keras", "extended_mtl_news.keras"])
        self.assertEqual(status, 200, body)
        self.assertEqual(body["news_end"], "2024-07-19")
        self.assertEqual(body["dates"][-1][:10], "2024-07-19")
        self.assertEqual(len(body["model_predictions"]), 2)

    def test_models_without_sentiment_still_use_the_newest_prices(self):
        status, body = self.call(["lstm.keras", "extended_mtl.keras"])
        self.assertEqual(status, 200, body)
        self.assertIsNone(body["news_end"])
        self.assertEqual(body["dates"][-1][:10], str(self.df.index[-1].date()))

    def test_different_test_periods_never_share_a_chart(self):
        for models in (["lstm.keras", "lstm_news.keras"], ["lstm_news.keras", "lstm.keras"]):
            status, body = self.call(models)
            self.assertEqual(status, 200, body)
            self.assertEqual([m["name"] for m in body["model_predictions"]], models[:1])
            self.assertEqual([m["name"] for m in body["skipped_models"]], models[1:])

    def test_sentiment_model_is_refused_on_other_assets(self):
        status, body = self.call(["lstm_news.keras"], "ETH-USD")
        self.assertEqual(status, 409)
        self.assertIn("Bitcoin news", body["error"])

    def test_mood_page_data_needs_no_language_model(self):
        with mock.patch.object(sa.requests.Session, "request", side_effect=AssertionError("network")):
            mood = asyncio.run(api.get_sentiment())
            day = asyncio.run(api.get_headlines(datetime.date(2024, 3, 1)))
        json.dumps([mood, day], allow_nan=False)
        self.assertEqual((mood["dates"][-1], mood["news_end"]), ("2024-07-19", "2024-07-19"))
        self.assertEqual({len(mood[k]) for k in ("dates", "actual_prices", "mood", "disagreement")}, {len(mood["dates"])})
        self.assertEqual([h["published_at"] for h in day["headlines"]], ["2024-03-01 12:00"])

        # The listed headline is the one behind that day's mood.
        rating = day["headlines"][0]["sentiment"]
        shown = mood["mood"][mood["dates"].index("2024-03-01")]
        self.assertAlmostEqual(shown, rating / (1 + config.SENTIMENT_SHRINKAGE), places=4)

    def test_mood_page_explains_missing_news(self):
        with mock.patch.object(api, "news_candles", side_effect=ValueError("No headlines stored yet.")):
            reply = asyncio.run(api.get_sentiment())
        self.assertEqual((reply.status_code, json.loads(reply.body)["error"]), (409, "No headlines stored yet."))

    def test_training_run_saves_a_sentiment_model(self):
        for kind in ("lstm", "extended_mtl"):
            with self.subTest(kind):
                state = dict(api.TRAINING_STATE, is_training=False, phase="")
                with mock.patch.object(api, "TRAINING_STATE", state):
                    asyncio.run(api.start_training(
                        epochs=1, oscillator_epochs=1, model_name=f"new_{kind}", model_type=kind,
                        oscillator_type="residual", ticker=None, sentiment=True))
                    deadline = time.time() + 60
                    while state["phase"] not in ("complete", "error") and time.time() < deadline:
                        time.sleep(0.05)
                self.assertEqual((state["phase"], state["error"]), ("complete", None))
                status, body = self.call([f"new_{kind}.keras"])
                self.assertEqual((status, body.get("news_end")), (200, "2024-07-19"))


if __name__ == "__main__":
    unittest.main()
