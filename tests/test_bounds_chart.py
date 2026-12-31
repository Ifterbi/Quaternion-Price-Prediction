"""
Offline tests for the price band chart.

Run from the project root:
    python -m unittest discover tests
"""

import json
import os
import re
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import bounds_chart as bc
import price_bounds as pb
from test_range_verdict import make_candles


class Bands(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.object(pb, "MIN_HISTORY", 60)
        patch.start()
        self.addCleanup(patch.stop)
        self.candles = make_candles(700)
        self.bands = bc.daily_bands(self.candles)

    def test_a_days_band_was_set_the_day_before(self):
        made = pb.forecast_bounds(self.candles, weekday=True)
        day = self.bands.index[50]
        self.assertEqual(self.bands.loc[day, "band_high"], made.loc[day - pd.Timedelta(days=1), "high"])

    def test_tomorrow_has_a_band_but_no_price(self):
        tomorrow = self.bands.iloc[-1]
        self.assertEqual(self.bands.index[-1], self.candles.index[-1] + pd.Timedelta(days=1))
        self.assertTrue(tomorrow["band_high"] > tomorrow["band_low"] and np.isnan(tomorrow["close"]))
        self.assertFalse(tomorrow["strong"] or tomorrow["weak"])

    def test_later_days_change_nothing_earlier(self):
        cut = self.candles.index[600]
        later = self.candles.copy()
        later.loc[cut:] = later.loc[cut:].to_numpy()[::-1] * 3
        before = slice(None, cut - pd.Timedelta(days=1))
        pd.testing.assert_frame_equal(self.bands.loc[before], bc.daily_bands(later).loc[before])

    def test_patterns(self):
        b, day = self.bands, pd.Timedelta(days=1)
        self.assertTrue(b["strong"].any() and b["weak"].any())
        for when in b.index[b["strong"]][1:]:
            self.assertTrue((b.loc[[when - day, when], "close"] > b.loc[[when - day, when], "band_high"]).all())
        self.assertTrue((b["close"] < b["band_low"])[b["weak"]].all())

    def test_weekday_is_used_only_when_asked_for(self):
        plain, with_day = (pb.forecast_bounds(self.candles, weekday=w) for w in (False, True))
        self.assertFalse(np.allclose(plain["high"].dropna(), with_day["high"].dropna()))

    def test_page_holds_the_data_and_the_library(self):
        page = bc.render(self.bands)
        data = json.loads(re.search(r"const data = (\{.*?\});", page).group(1))
        self.assertEqual(len(data["days"]), len(self.bands))
        self.assertIsNone(data["close"][-1])
        self.assertNotIn("/*CHART_JS*/", page)


if __name__ == "__main__":
    unittest.main()
