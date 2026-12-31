"""
A signal learned from how the Bitcoin price moves around its expected range.

Each day's band, the expected high to low, was forecast the day before
(price_bounds.py).  One day is one quaternion:

    position  where the close landed: 0 the middle, 1 the top, -1 the bottom
    over      how far the high went past the expected high, in band widths
    under     how far the low went past the expected low, in band widths
    width     how wide the band is, compared with its last 90 days

The quaternion LSTM reads the last 30 days and gives the chance that the price
is higher five days later.  Above 50% is "buy", otherwise "sell".

The models it is compared with, the days, the trading costs and the rule for
calling the signal real are all those of signal_qnn.py, fixed before this ran.
Only the inputs are different.

    python band_signal.py             # train everything, then summarise
    python band_signal.py --summary   # summarise the saved results
"""

import os

import numpy as np
import pandas as pd

import config
import signal_qnn
from price_bounds import forecast_bounds

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "band_signal.csv")
INPUTS = ["position", "over", "under", "width"]
WIDTH_WINDOW = 90


def band_inputs(candles: pd.DataFrame) -> pd.DataFrame:
    """The four inputs for each day, known at that day's close."""
    bands = np.log(forecast_bounds(candles, weekday=True).shift(1))
    close, high, low = (np.log(candles[c]) for c in ("Close", "High", "Low"))
    width = bands["high"] - bands["low"]
    return pd.DataFrame({
        "position": (close - (bands["high"] + bands["low"]) / 2) / (width / 2),
        "over": (high - bands["high"]) / width,
        "under": (bands["low"] - low) / width,
        "width": np.log(width / width.rolling(WIDTH_WINDOW).mean()),
    })[INPUTS]


if __name__ == "__main__":
    signal_qnn.main(__doc__, RESULTS_PATH, band_inputs)
