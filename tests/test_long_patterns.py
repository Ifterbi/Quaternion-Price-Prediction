"""
Offline tests for the search for long-term patterns.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import long_patterns as lp


def random_close(days=4000, seed=0):
    rng = np.random.default_rng(seed)
    size = 0.015 * np.exp(0.7 * np.sin(np.arange(days) / 90))
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 1, days) * size)),
                     index=pd.date_range("2005-01-03", periods=days))


def random_markets(count=3, days=4000):
    """Real events, but returns that have nothing to do with them."""
    out = {}
    for seed in range(count):
        fired = lp.find_events(random_close(days, seed))
        out[str(seed)] = fired, pd.Series(np.random.default_rng(100 + seed).normal(0, 0.02, len(fired)), index=fired.index)
    return out


class Events(unittest.TestCase):
    def test_later_prices_change_nothing_earlier(self):
        close = random_close(2000)
        later = close.copy()
        later.iloc[1500:] *= np.linspace(1, 5, 500)
        cut = close.index[1499]
        a, b = lp.find_events(close).loc[:cut], lp.find_events(later).loc[:cut]
        self.assertGreater(len(a), 1000)
        pd.testing.assert_frame_equal(a, b)

    def test_every_event_happens_and_only_on_the_day_it_starts(self):
        fired = pd.concat([lp.find_events(random_close(seed=s)) for s in range(3)])
        self.assertEqual(list(fired), lp.EVENTS)
        self.assertTrue(fired.any().all(), fired.sum())
        self.assertFalse((fired & fired.shift(1, fill_value=False)).any().any())

    def test_patterns_use_each_indicator_once(self):
        sets = lp.patterns(3)
        self.assertEqual(len(sets), 960)
        self.assertTrue(all(len(set(s // 2)) == 3 for s in sets))
        self.assertEqual(len(lp.listing()), 20 * 2 + 180 * 4 + 960 * 4)


class Complete(unittest.TestCase):
    def test_all_three_must_fire_within_the_span(self):
        fired = np.zeros((20, 3), bool)
        fired[2, 0] = fired[4, 1] = fired[6, 2] = True   # Spans five days.
        sets = np.array([[0, 1, 2]])
        self.assertEqual(np.flatnonzero(lp.find_complete(fired, sets, 5)).tolist(), [6])
        self.assertEqual(np.flatnonzero(lp.find_complete(fired, sets, 4)).tolist(), [])

    def test_after_measures_from_the_day_it_completes(self):
        index = pd.date_range("2020-01-01", periods=800)
        fired = pd.DataFrame(False, index=index, columns=lp.EVENTS)
        fired.iloc[400, [0, 2]] = True
        fired.iloc[410, 4] = True
        ahead = pd.Series(0.0, index=index)
        ahead.iloc[409] = 1.0   # Too early to count.
        ahead.iloc[410] = np.log(1.1)
        table = lp.listing()
        same = table["events"].map(lambda e: e == (0, 2, 4))
        pattern = table[same & (table["apart"] == 1) & (table["ahead"] == 3)].iloc[0]
        result = lp.after({"x": (fired, ahead)}, pattern)
        self.assertEqual(result["times"], 1)
        self.assertAlmostEqual(result["move_%"], 10)


class Search(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = lp.listing()
        cls.markets = random_markets(5)
        cls.split = "2011-01-01"
        cls.parts = {k: lp.evaluate(cls.markets, *span, slides=200)
                     for k, span in {"early": (None, cls.split), "late": (cls.split, None)}.items()}

    def test_strength_matches_a_direct_calculation(self):
        slides = 50
        strength, _ = lp.evaluate(self.markets, slides=slides)
        self.assertEqual(strength.shape, (len(self.table), slides + 1))
        k = int(self.parts["early"][1][self.table["size"] == 3].argmax()) + int((self.table["size"] < 3).sum())
        p = self.table.loc[k]
        n = len(next(iter(self.markets.values()))[0]) - 1  # The last day has no return yet.
        offsets = np.concatenate([[0], np.random.default_rng(0).integers(n // 20, n - n // 20, slides)])
        raw = np.zeros(slides + 1)
        days = 0
        for fired, ahead in self.markets.values():
            done = lp.find_complete(fired.to_numpy(), np.array([p.events]), p.apart * 30)[:, 0]
            held = pd.Series(done).rolling(p.ahead * 30, min_periods=1).max().to_numpy()[:n]
            r = ahead.to_numpy()[:n]
            r = (r - r.mean()) / r.std(ddof=1)
            raw += [held @ np.roll(r, o) for o in offsets]
            days += held.sum()
        raw /= days ** 0.5
        np.testing.assert_allclose(strength[k], (raw - raw[1:].mean()) / raw[1:].std(), atol=2e-3)

    def test_pure_luck_does_not_persist(self):
        (early, times), (late, _) = self.parts["early"], self.parts["late"]
        usable = ((self.table["size"] == 3) & (times >= lp.MIN_TIMES)).to_numpy()
        self.assertGreater(usable.sum(), 100)
        self.assertGreater(lp.persistence(early, late, usable)[1], 0.02)

    def test_a_planted_pattern_is_found_and_holds_up(self):
        times = self.parts["early"][1]
        k = int(self.table[(self.table["size"] == 3) & (times >= 20) & (times <= 30)].index[0])
        p, planted = self.table.loc[k], {}
        for name, (fired, ahead) in self.markets.items():
            done = lp.find_complete(fired.to_numpy(), np.array([p.events]), p.apart * 30)
            held = lp._recent(done, p.ahead * 30)[:, 0]
            planted[name] = fired, ahead + 0.006 * held
        early, times = lp.evaluate(planted, None, self.split, slides=200)
        late, _ = lp.evaluate(planted, self.split, None, slides=200)
        best = lp.pick_best(early, times, self.table)
        self.assertIn(p.events, self.table.loc[best, "events"].tolist())
        self.assertGreater(late[k, 0], late[k, 1:].max())


if __name__ == "__main__":
    unittest.main()
