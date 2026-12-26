"""
Offline tests for the daily sentiment features, mainly that they never see the
future.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest
from contextlib import closing

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import news_fetcher as nf
import sentiment_analyzer as sa
import sentiment_features as sf
from config import NEWS_SAFETY_HOURS, SENTIMENT_SHRINKAGE

DAYS = pd.date_range("2024-01-08", "2024-01-14")


def scored(rows):
    """rows: (UTC time, sentiment)"""
    df = pd.DataFrame(rows, columns=["published_at", "sentiment"])
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, format="ISO8601")
    return df


def random_news(n=400, seed=0):
    rng = np.random.default_rng(seed)
    seconds = rng.integers(0, len(DAYS) * 86400, n)
    df = pd.DataFrame(
        {
            "published_at": DAYS[0].tz_localize("UTC") + pd.to_timedelta(seconds, unit="s"),
            "sentiment": rng.choice([-1, -0.5, 0, 0.5, 1], n),
        }
    )
    return df


class NoFutureNews(unittest.TestCase):
    def test_each_row_can_be_computed_before_its_close(self):
        """Dropping everything after the cut-off must change nothing up to that day."""
        news = random_news()
        full = sf.daily_sentiment(news, DAYS)
        for day in DAYS:
            close = (day + pd.Timedelta(days=1)).tz_localize("UTC")
            known = news[news["published_at"] < close - pd.Timedelta(hours=NEWS_SAFETY_HOURS)]
            pd.testing.assert_frame_equal(
                sf.daily_sentiment(known, DAYS).loc[:day], full.loc[:day]
            )

    def test_article_stamped_five_hours_early_is_still_not_seen_early(self):
        """Really published just after midnight on the 11th, stamped on the 10th."""
        got = sf.daily_sentiment(scored([("2024-01-10T19:00:01", 1.0)]), DAYS)
        self.assertEqual(got.loc["2024-01-10", "has_news"], 0)
        self.assertEqual(got.loc["2024-01-11", "has_news"], 1)

    def test_cut_off_is_exact(self):
        got = sf.usable_day(scored([("2024-01-10T18:59:59", 0), ("2024-01-10T19:00:00", 0)])["published_at"])
        self.assertEqual(got.tolist(), ["2024-01-10", "2024-01-11"])

    def test_other_timezones_are_converted_not_assumed(self):
        times = pd.Series(pd.to_datetime(["2024-01-11 03:00"])).dt.tz_localize("Asia/Tehran")
        self.assertEqual(sf.usable_day(times).tolist(), ["2024-01-11"])  # 23:30 UTC on the 10th
        with self.assertRaises(ValueError):
            sf.usable_day(times.dt.tz_localize(None))


class Values(unittest.TestCase):
    def day(self, *sentiments):
        rows = [(f"2024-01-10T{h:02d}:00:00", s) for h, s in enumerate(sentiments)]
        return sf.daily_sentiment(scored(rows), DAYS).loc["2024-01-10"]

    def test_average_is_pulled_to_neutral_on_thin_days(self):
        k = SENTIMENT_SHRINKAGE
        self.assertAlmostEqual(self.day(1.0)["sentiment_mean"], 1 / (1 + k))
        self.assertAlmostEqual(self.day(*[1.0] * 18)["sentiment_mean"], 18 / (18 + k))

    def test_disagreement(self):
        self.assertEqual(self.day(0.5, 0.5, 0.5)["sentiment_disagreement"], 0)
        self.assertEqual(self.day(1.0)["sentiment_disagreement"], 0)
        split, mixed = self.day(1, -1, 1, -1), self.day(0.5, 0, 0.5, 0)
        self.assertGreater(split["sentiment_disagreement"], mixed["sentiment_disagreement"])
        self.assertAlmostEqual(split["sentiment_mean"], 0)

    def test_has_news_separates_neutral_news_from_no_news(self):
        got = sf.daily_sentiment(scored([("2024-01-10T08:00:00", 0.0)]), DAYS)
        self.assertEqual(got.loc["2024-01-10"].tolist(), [0, 0, 1])
        self.assertEqual(got.loc["2024-01-09"].tolist(), [0, 0, 0])

    def test_values_stay_in_range_and_follow_the_requested_days(self):
        days = DAYS[[5, 1, 3]].tz_localize("UTC")
        got = sf.daily_sentiment(random_news(), days)
        self.assertEqual(got.columns.tolist(), sf.SENTIMENT_FEATURES)
        pd.testing.assert_index_equal(got.index, days)
        self.assertFalse(got.isna().any().any())
        self.assertTrue(got["sentiment_mean"].between(-1, 1).all())
        self.assertTrue(got["sentiment_disagreement"].between(0, 1).all())

    def test_no_headlines_at_all(self):
        got = sf.daily_sentiment(random_news(0), DAYS)
        self.assertEqual(got.to_numpy().sum(), 0)
        self.assertEqual(got.shape, (len(DAYS), 3))


class Stored(unittest.TestCase):
    def test_reads_scores_and_reports_missing_ones(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "news.db")
            raw = pd.DataFrame(
                {
                    "published_at": pd.to_datetime(["2024-01-10T08:00", "2024-01-11T08:00"], utc=True),
                    "source": "s", "title": ["Bitcoin up", "Bitcoin down"], "url": None,
                }
            )
            with closing(nf.connect(path)) as conn:
                nf.save_headlines(conn, nf.clean_headlines(raw))
                sa.load_scores(conn)  # Creates the table.
                conn.execute(
                    "INSERT INTO sentiment_scores VALUES (?, ?, ?, 0.5, 'high', 'high', '')",
                    ("Bitcoin up", sa.SENTIMENT_MODEL, sa.PROMPT_VERSION),
                )
                conn.commit()
            with self.assertLogs("sentiment_features", "WARNING") as logs:
                got = sf.load_daily_sentiment(DAYS, path)
            late = pd.DataFrame({
                "published_at": pd.to_datetime(["2024-01-10T19:30"], utc=True),
                "source": "s", "title": ["Bitcoin late"], "url": None,
            })
            with closing(nf.connect(path)) as conn:
                nf.save_headlines(conn, nf.clean_headlines(late))
            day, next_day = (sf.headlines_for_day(d, path) for d in ("2024-01-10", "2024-01-11"))
        self.assertEqual(day["title"].tolist(), ["Bitcoin up"])
        self.assertEqual(next_day["title"].tolist(), ["Bitcoin down", "Bitcoin late"])
        self.assertTrue(next_day["sentiment"].isna().all())
        self.assertIn("1 of 2 headlines have no score", logs.output[0])
        self.assertEqual(got["has_news"].sum(), 1)
        self.assertAlmostEqual(got.loc["2024-01-10", "sentiment_mean"], 0.5 / (1 + SENTIMENT_SHRINKAGE))


if __name__ == "__main__":
    unittest.main()
