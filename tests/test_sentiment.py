"""
Offline tests for headline sentiment.  Ollama is replaced by a stand-in.

Run from the project root:
    python -m unittest discover tests
"""

import json
import os
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sentiment_analyzer as sa
from news_fetcher import connect

GOOD = {"sentiment": 0.5, "relevance": "high", "confidence": "low"}


class Masking(unittest.TestCase):
    def test_hides_coins_dates_and_prices(self):
        cases = {
            "Bitcoin (BTC) hits $69,000 on Nov 10, 2021": "Coin A hits [price] on [date]",
            "ETH and XRP trail BTC, ETH up 5%": "Coin B and Coin C trail Coin A, Coin B up 5%",
            "BTC tops $58K; USD 38k next": "Coin A tops [price]; [price] next",
            "Price analysis 12/27: BTC, SOL": "Price analysis [date]: Coin A, Coin B",
            "Bitcoin analysis 26.10.2020": "Coin A analysis [date]",
            "Bitcoin in 2024": "Coin A in [year]",
        }
        for title, want in cases.items():
            self.assertEqual(sa.mask_headline(title), want)

    def test_keeps_what_the_rating_needs(self):
        for text in (
            "falls 24%", "$319 Million outflow", "a $1.5B buy", "near the link", "3,000 users",
        ):
            self.assertEqual(sa.mask_headline(f"Bitcoin: {text}"), f"Coin A: {text}")


class Replies(unittest.TestCase):
    def test_valid_reply(self):
        got = sa.parse_reply(
            '{"sentiment": "very_bearish", "relevance": "high", "confidence": "medium"}'
        )
        self.assertEqual(got, {"sentiment": -1.0, "relevance": "high", "confidence": "medium"})

    def test_malformed_replies_are_refused(self):
        for bad in (
            "", "{", "[]", "{}",
            '{"sentiment": "great", "relevance": "high", "confidence": "low"}',
            '{"sentiment": "bullish", "relevance": "huge", "confidence": "low"}',
        ):
            with self.assertRaises(ValueError):
                sa.parse_reply(bad)

    def test_only_the_masked_headline_is_sent(self):
        reply = mock.Mock()
        reply.json.return_value = {
            "message": {"content": '{"sentiment":"bullish","relevance":"high","confidence":"low"}'}
        }
        with mock.patch.object(sa.requests, "post", return_value=reply) as post:
            self.assertEqual(sa.score_title("Bitcoin tops $58K in 2021"), GOOD)
        sent = json.dumps(post.call_args.kwargs["json"])
        self.assertIn("Coin A tops [price] in [year]", sent)
        for hidden in ("Bitcoin", "58K", "2021"):
            self.assertNotIn(hidden, sent)


class Cache(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.conn = connect(os.path.join(tmp.name, "news.db"))
        self.addCleanup(self.conn.close)
        for p in (
            mock.patch.object(sa, "check_ollama"),
            mock.patch.object(sa, "score_title", return_value=GOOD),
        ):
            p.start()
            self.addCleanup(p.stop)

    def run_scoring(self, titles, **kw):
        return sa.score_headlines(self.conn, titles, **kw)

    def test_nothing_is_scored_twice(self):
        self.assertEqual(self.run_scoring(["a", "b", "a"]), (2, 0))
        self.assertEqual(self.run_scoring(["a", "b", "c"]), (1, 0))
        self.assertEqual(sa.score_title.call_count, 3)
        self.assertEqual(sorted(sa.load_scores(self.conn)["title"]), ["a", "b", "c"])

    def test_new_model_or_prompt_scores_again(self):
        self.run_scoring(["a"])
        self.assertEqual(self.run_scoring(["a"], model="other"), (1, 0))
        with mock.patch.object(sa, "PROMPT_VERSION", "changed"):
            self.assertTrue(sa.load_scores(self.conn).empty)
            self.assertEqual(self.run_scoring(["a"]), (1, 0))
        self.assertEqual(len(sa.load_scores(self.conn)), 1)

    def test_failed_headline_is_skipped_then_retried(self):
        def flaky(title, model):
            if title == "bad":
                raise ValueError("nonsense")
            return GOOD

        sa.score_title.side_effect = flaky
        self.assertEqual(self.run_scoring(["a", "bad", "b"]), (2, 1))
        sa.score_title.side_effect = None
        self.assertEqual(self.run_scoring(["a", "bad", "b"]), (1, 0))

    def test_stops_when_ollama_dies_and_keeps_finished_scores(self):
        self.run_scoring(["done"])
        sa.score_title.side_effect = requests.ConnectionError("gone")
        with self.assertRaises(sa.OllamaUnavailable):
            self.run_scoring([str(i) for i in range(100)], max_failures=5)
        self.assertLess(sa.score_title.call_count, 30)
        self.assertEqual(sa.load_scores(self.conn)["title"].tolist(), ["done"])


class Availability(unittest.TestCase):
    def test_not_running(self):
        with mock.patch.object(sa.requests, "get", side_effect=requests.ConnectionError):
            with self.assertRaisesRegex(sa.OllamaUnavailable, "Start the Ollama app"):
                sa.check_ollama()

    def test_model_missing_or_present(self):
        reply = mock.Mock()
        with mock.patch.object(sa.requests, "get", return_value=reply):
            reply.json.return_value = {"models": [{"name": "other:latest"}]}
            with self.assertRaisesRegex(sa.OllamaUnavailable, "ollama pull"):
                sa.check_ollama("qwen3:8b")
            sa.check_ollama("other")


class Agreement(unittest.TestCase):
    def test_numbers(self):
        a = ["bullish", "bullish", "bearish", "neutral"]
        b = ["bullish", "bearish", "bearish", "neutral"]
        got = sa.agreement(a, b)
        self.assertEqual((got["n"], got["agree"], got["opposite"], got["majority"]), (4, 0.75, 1, 0.5))
        self.assertAlmostEqual(got["kappa"], (0.75 - 5 / 16) / (1 - 5 / 16))

    def test_your_labels_win(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "labels.csv")
            pd.DataFrame(
                {
                    "title": ["a", "b"],
                    "claude_label": ["bullish", "bullish"],
                    "your_label": [" Bearish ", ""],
                }
            ).to_csv(path, index=False, encoding="utf-8-sig")
            self.assertEqual(sa.read_labels(path)["label"].tolist(), ["bearish", "bullish"])
            pd.DataFrame(
                {"title": ["a"], "claude_label": ["bullish"], "your_label": ["up"]}
            ).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "up"):
                sa.read_labels(path)


if __name__ == "__main__":
    unittest.main()
