"""
Offline tests for the headline store.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest
from contextlib import closing

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import news_fetcher as nf


def articles(rows):
    """rows: (UTC time, source, title)"""
    df = pd.DataFrame(rows, columns=["published_at", "source", "title"])
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    df["url"] = None
    return df


def busy_day(day="2024-01-10", sites=("a", "b", "c"), each=30, tag=""):
    return [
        (f"{day}T{i % 24:02d}:{i:02d}:00", s, f"Bitcoin story {tag}{s} {i}")
        for s in sites
        for i in range(each)
    ]


class Cleaning(unittest.TestCase):
    def test_keeps_only_bitcoin_titles(self):
        titles = {
            "Bitcoin hits a new high": True,
            "Why $BTC fell": True,
            "BTCUSD outlook": True,
            "Bitcoin Cash forks from Bitcoin": True,
            "Cash App adds Bitcoin Cash App fees": True,
            "Bitcoin Cash (BCH) rallies": False,
            "Bitcoin SV delisted": False,
            "Ethereum gains": False,
            "WBTC supply grows": False,
        }
        got = nf.mentions_bitcoin(pd.Series(list(titles)))
        self.assertEqual(dict(zip(titles, got)), titles)

    def test_tidies_titles_and_drops_unusable_rows(self):
        raw = articles(
            [
                ("2024-01-10", "a", " Bitcoin&#8217;s\n big   day "),
                ("2024-01-10", "a", None),
                (None, "a", "Bitcoin with no date"),
            ]
        )
        self.assertEqual(nf.clean_headlines(raw)["title"].tolist(), ["Bitcoin\u2019s big day"])

    def test_refuses_times_without_a_timezone(self):
        raw = articles([("2024-01-10", "a", "Bitcoin")])
        raw["published_at"] = raw["published_at"].dt.tz_localize(None)
        with self.assertRaises(ValueError):
            nf.clean_headlines(raw)


class Dataset(unittest.TestCase):
    def test_iran_time_becomes_utc_and_lands_on_the_right_day(self):
        cases = [  # dataset time, true UTC time
            ("2024-01-09 00:52:23.000000", "2024-01-08T21:22:23Z"),  # winter, day changes
            ("2022-07-15 02:31:37.000000", "2022-07-14T22:01:37Z"),  # summer time
            ("2024-07-08 12:31:00.000000", "2024-07-08T09:01:00Z"),  # summer time abolished
            ("2021-09-21 23:30:00.000000", "2021-09-21T20:00:00Z"),  # repeated hour: later one
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "news.csv")
            pd.DataFrame(
                {
                    "published_on": [c[0] for c in cases],
                    "title": [f"Bitcoin {i}" for i in range(len(cases))],
                    "url": "u",
                    "source": "s",
                    "body": "ignored",
                }
            ).to_csv(path, index=False)
            got = nf.clean_headlines(nf.read_coindesk_dataset(path))
        self.assertEqual(got["published_at"].tolist(), [c[1] for c in cases])
        self.assertEqual(got["day"].tolist(), [c[1][:10] for c in cases])


class Selection(unittest.TestCase):
    def pick(self, rows, limit=20):
        return nf.select_headlines(nf.clean_headlines(articles(rows)), limit)

    def test_caps_each_day_and_spreads_across_sites(self):
        rows = busy_day(each=30) + busy_day("2024-01-11", each=2)
        got = self.pick(rows)
        self.assertEqual(got.groupby("day").size().tolist(), [20, 6])
        first = got[got["day"] == "2024-01-10"]["source"].value_counts()
        self.assertEqual(sorted(first), [6, 7, 7])

    def test_small_sites_are_not_crowded_out(self):
        rows = busy_day(sites=("big",), each=50) + busy_day(sites=("x", "y"), each=1)
        got = self.pick(rows)["source"].value_counts().to_dict()
        self.assertEqual(got, {"big": 18, "x": 1, "y": 1})

    def test_more_sites_than_slots_gives_one_each(self):
        got = self.pick(busy_day(sites=[f"s{i}" for i in range(30)], each=5))
        self.assertEqual((len(got), got["source"].nunique()), (20, 20))

    def test_same_title_on_one_day_is_kept_once_at_its_earliest(self):
        got = self.pick(
            [
                ("2024-01-10T09:00", "b", "BITCOIN: up!"),
                ("2024-01-10T08:00", "a", "Bitcoin up"),
                ("2024-01-11T08:00", "a", "Bitcoin up"),
            ]
        )
        self.assertEqual(
            got[["day", "source"]].values.tolist(),
            [["2024-01-10", "a"], ["2024-01-11", "a"]],
        )

    def test_pick_does_not_depend_on_input_order(self):
        rows = busy_day()
        pd.testing.assert_frame_equal(self.pick(rows), self.pick(rows[::-1]))


class Store(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "news.db")

    def save(self, rows):
        with closing(nf.connect(self.path)) as conn:
            nf.save_headlines(conn, nf.clean_headlines(articles(rows)))

    def test_importing_twice_changes_nothing(self):
        self.save(busy_day())
        before = nf.load_headlines(path=self.path)
        self.save(busy_day())
        pd.testing.assert_frame_equal(before, nf.load_headlines(path=self.path))
        self.assertEqual(len(before), 20)

    def test_batches_give_the_same_pick_as_one_import(self):
        a, b = busy_day(tag="early "), busy_day(sites=("c", "d"), tag="late ")
        self.save(a)
        self.save(b)
        got = nf.load_headlines(path=self.path)
        want = nf.select_headlines(nf.clean_headlines(articles(a + b)))
        self.assertEqual(sorted(got["title"]), sorted(want["title"]))

    def test_other_days_are_left_alone(self):
        self.save(busy_day("2024-01-10"))
        before = nf.load_headlines(end="2024-01-10", path=self.path)
        self.save(busy_day("2024-01-12", each=1))
        pd.testing.assert_frame_equal(
            before, nf.load_headlines(end="2024-01-10", path=self.path)
        )

    def test_coverage_shows_days_without_news(self):
        self.save(busy_day("2024-01-10", each=1) + busy_day("2024-01-12", each=30))
        cov = nf.daily_coverage(self.path)
        self.assertEqual(cov["headlines"].tolist(), [3, 0, 20])
        self.assertEqual(cov["sites"].tolist(), [3, 0, 3])

    def test_empty_store(self):
        self.save([])
        self.assertTrue(nf.load_headlines(path=self.path).empty)
        self.assertTrue(nf.daily_coverage(self.path).empty)


if __name__ == "__main__":
    unittest.main()
