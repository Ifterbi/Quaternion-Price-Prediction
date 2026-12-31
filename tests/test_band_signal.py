"""
Offline tests for the signal learned from price and its expected range.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import band_signal as bs
import price_bounds as pb
import sentiment_qnn
import signal_qnn as sig
from test_range_verdict import make_candles


class BandSignal(unittest.TestCase):
    CUT = "2025-03-01"

    def setUp(self):
        for patch in (mock.patch.object(pb, "MIN_HISTORY", 60),
                      mock.patch.multiple(sentiment_qnn, SEQUENCE_LENGTH=5, MAX_EPOCHS=2),
                      mock.patch.object(sig, "PERIOD_STARTS", ["2025-02-01", "2025-04-01"])):
            patch.start()
            self.addCleanup(patch.stop)
        self.candles = make_candles(500)
        self.changed = self.candles.copy()
        self.changed.loc[self.CUT:] = self.changed.loc[self.CUT:].to_numpy()[::-1] * 3

    def test_inputs_match_the_band_set_the_day_before(self):
        values, made = bs.band_inputs(self.candles), pb.forecast_bounds(self.candles, weekday=True)
        t = 300
        top, bottom = made["high"].iloc[t - 1], made["low"].iloc[t - 1]
        day, width = self.candles.iloc[t], np.log(top / bottom)
        self.assertAlmostEqual(values["position"].iloc[t], 2 * np.log(day["Close"] / bottom) / width - 1)
        self.assertAlmostEqual(values["over"].iloc[t], np.log(day["High"] / top) / width)
        self.assertAlmostEqual(values["under"].iloc[t], np.log(bottom / day["Low"]) / width)

    def test_none_is_missing_after_warming_up(self):
        known = np.isfinite(bs.band_inputs(self.candles).to_numpy()).all(axis=1)
        self.assertTrue(known[known.argmax():].all())
        self.assertLess(known.argmax(), 200)

    def test_later_days_do_not_change_earlier_inputs(self):
        before = slice(None, pd.Timestamp(self.CUT) - pd.Timedelta(days=1))
        pd.testing.assert_frame_equal(
            bs.band_inputs(self.candles).loc[before], bs.band_inputs(self.changed).loc[before])

    def test_a_chance_uses_the_bands_but_nothing_from_later_days(self):
        def chances(candles, function, *args):
            with mock.patch.multiple(sig, _candles=candles, _inputs=bs.band_inputs(candles)):
                return function(*args)

        for function, *args in [(sig.run_one, "qnn", 0, 1), (sig.run_simple, 0)]:
            with self.subTest(args=args):
                a, b = (chances(c, function, *args) for c in (self.candles, self.changed))
                self.assertTrue(a["chance"].between(0, 1).all())
                before = (a["date"] < self.CUT).to_numpy()
                self.assertTrue(before.any() and not before.all())
                np.testing.assert_array_equal(a["chance"][before], b["chance"][before])
                self.assertFalse(np.array_equal(a["chance"][~before], b["chance"][~before]))


if __name__ == "__main__":
    unittest.main()
