"""
Straight-line forecast of the next day's high and low.

How far tomorrow's high will be above today's close is a weighted sum of how far
recent highs were above, and recent lows below, the close before them (averages
over the last 1, 7 and 30 days).  The low has its own weights.

These are expected values, not limits: the price often goes past them.
"""

import numpy as np
import pandas as pd

SPANS = [1, 7, 30]
MIN_HISTORY = 365  # Days to learn from before the first forecast.
NARROW = 0.2       # Narrower than 80% of the past year.


def moves(candles: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """How far each day's high went above, and its low below, the previous close (log)."""
    before = candles["Close"].shift(1)
    return np.log(candles["High"] / before), np.log(before / candles["Low"])


def forecast_bounds(candles: pd.DataFrame, weekday: bool = False) -> pd.DataFrame:
    """Expected high and low of the day after each row, as prices.

    Row t uses only candles up to and including t, for the weights as well: they
    are fitted again every day.  Rows without enough history are NaN.

    With *weekday*, the forecast also knows which day of the week is next:
    weekends are usually quieter.
    """
    up, down = moves(candles)
    known = np.column_stack(
        [np.ones(len(candles))] + [m.rolling(days).mean() for m in (up, down) for days in SPANS])
    if weekday:
        angle = 2 * np.pi * ((candles.index.dayofweek + 1) % 7) / 7
        known = np.column_stack([known, np.sin(angle), np.cos(angle)])
    targets = np.column_stack([up.shift(-1), down.shift(-1)])

    # Row t's own target is only known tomorrow, so its weights use rows before t.
    usable = np.isfinite(known).all(axis=1) & np.isfinite(targets).all(axis=1)
    x, y = np.where(usable[:, None], known, 0), np.where(usable[:, None], targets, 0)
    xx = np.cumsum(x[:, :, None] * x[:, None, :], axis=0)
    xy = np.cumsum(x[:, :, None] * y[:, None, :], axis=0)
    rows = np.flatnonzero(np.cumsum(usable) > MIN_HISTORY)
    result = np.full((len(candles), 2), np.nan)
    if len(rows):
        weights = np.linalg.solve(xx[rows - 1], xy[rows - 1])
        result[rows] = np.einsum("nf,nft->nt", known[rows], weights)

    # A bound on the wrong side of today's close would make no sense.
    move = np.maximum(result, 0)
    close = candles["Close"].to_numpy(dtype=float)
    return pd.DataFrame(
        {"high": close * np.exp(move[:, 0]), "low": close * np.exp(-move[:, 1])}, index=candles.index)


def daily_bands(candles: pd.DataFrame) -> pd.DataFrame:
    """One row per day with the band set the day before, plus one for tomorrow.

    ``strong`` marks a second close in a row above the band.  ``weak`` marks a
    close below it while bands are narrow for the past year, leaving out the
    weekday so that ordinary weekends don't count as narrow.
    """
    tomorrow = candles.index[-1] + pd.Timedelta(days=1)
    days = candles.index.append(pd.DatetimeIndex([tomorrow]))
    bands = forecast_bounds(candles, weekday=True).reindex(days).shift(1)
    plain = forecast_bounds(candles).reindex(days).shift(1)
    rank = np.log(plain["high"] / plain["low"]).rolling(365).rank(pct=True)

    out = candles[["Close", "High", "Low"]].reindex(days)
    out.columns = ["close", "day_high", "day_low"]
    out["band_high"], out["band_low"] = bands["high"], bands["low"]
    out["width"] = (out["band_high"] / out["band_low"] - 1) * 100
    above, below = out["close"] > out["band_high"], out["close"] < out["band_low"]
    out["strong"] = above & above.shift(1, fill_value=False)
    out["weak"] = below & (rank < NARROW)
    return out[rank.notna()]
