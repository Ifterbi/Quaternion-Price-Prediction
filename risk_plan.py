"""
How far the price may move, and how much to hold because of it.

Likely range: price_bounds.py forecasts tomorrow's high and low.  Those are
averages, so the price passes them often.  Here past forecasts are compared with
what followed, and stretched until the price stayed inside 80% of the time.  The
same is done for the week ahead.

Risk rule, to limit losses rather than raise returns:

    trend   hold only while the close is above its 200-day average
    size    hold less when tomorrow's expected range is wider than usual:
            usual / expected, never more than 100%
    both    the two together

In testing, the size part did not help, so the app uses the trend part alone.

Row t uses only days up to and including t.  The settings were fixed before
testing and not tuned.
"""

import numpy as np
import pandas as pd

from price_bounds import forecast_bounds
from trading_rules import year_length

COVERAGE = 0.8
TREND_DAYS = 200
STEP = 0.1        # Leave the holding alone until it is off by this much.
LEARN_YEARS = 3   # How far back to judge past forecasts.
SMALLEST = 1e-4   # Stops a forecast of no move at all from dividing by zero.


def horizons(index: pd.DatetimeIndex) -> dict[str, int]:
    """Rows in the next day and the next week."""
    return {"day": 1, "week": 7 if year_length(index) == 365 else 5}


def reach(candles: pd.DataFrame, days: int) -> tuple[pd.Series, pd.Series]:
    """How far the price went above and below each close in the next *days* rows (log)."""
    close = candles["Close"]
    top = candles["High"].rolling(days).max().shift(-days)
    bottom = candles["Low"].rolling(days).min().shift(-days)
    return np.log(top / close).clip(lower=0), np.log(close / bottom).clip(lower=0)


def likely_range(candles: pd.DataFrame, days: int = 1, use_forecast: bool = True) -> pd.DataFrame:
    """High and low that the next *days* rows should stay within 80% of the time.

    Without the forecast, only the usual size of past moves is used.
    """
    close = candles["Close"].astype(float)
    window = LEARN_YEARS * year_length(candles.index)
    bounds = forecast_bounds(candles, weekday=days == 1)
    expected = np.log(bounds["high"] / close), np.log(close / bounds["low"])
    edges = []
    for moved, forecast in zip(reach(candles, days), expected):
        size = forecast.clip(lower=SMALLEST) if use_forecast else forecast.where(forecast.isna(), 1.0)
        # Only moves that are over by now: the last one started *days* rows ago.
        stretch = (moved / size).shift(days).rolling(window, min_periods=window // LEARN_YEARS)
        # Leaving out a tenth on each side keeps 80% inside.
        edges.append(size * stretch.quantile((1 + COVERAGE) / 2))
    return pd.DataFrame({"high": close * np.exp(edges[0]), "low": close * np.exp(-edges[1])})


def range_score(candles: pd.DataFrame, days: int, use_forecast: bool) -> pd.DataFrame:
    """Whether each day's range held, and its score in % (lower is better)."""
    close = candles["Close"].astype(float)
    edge = likely_range(candles, days, use_forecast)
    up, down = np.log(edge["high"] / close), np.log(close / edge["low"])
    went_up, went_down = reach(candles, days)
    missed = (went_up - up).clip(lower=0) + (went_down - down).clip(lower=0)
    score = (up + down) + 2 / (1 - COVERAGE) * missed
    return pd.DataFrame({"inside": (missed <= 1e-12).astype(float), "score": score * 100,
                         "width": (up + down) * 100}).where(score.notna())


def _steady(target: np.ndarray) -> np.ndarray:
    """Follow *target* in steps, so small changes don't cost a trade.  Selling out is immediate."""
    held = np.full(len(target), np.nan)
    now = np.nan
    for t, wanted in enumerate(target):
        if np.isnan(now) or wanted == 0 or abs(wanted - now) >= STEP:
            now = wanted
        held[t] = now
    return held


def risk_plan(candles: pd.DataFrame) -> pd.DataFrame:
    """Share of the money to hold in the asset, 0 to 1, with the reasons for it."""
    close = candles["Close"].astype(float)
    average = close.rolling(TREND_DAYS).mean()
    # Without the weekday, or quiet weekends would cause trades every week.
    bounds = forecast_bounds(candles)
    expected = np.log(bounds["high"] / bounds["low"]).clip(lower=SMALLEST)
    usual = expected.rolling(year_length(candles.index)).median()
    size = (usual / expected).clip(upper=1)
    out = pd.DataFrame({"average": average, "expected": expected, "usual": usual}).dropna()
    trend = (close > average).astype(float)[out.index]
    size = size[out.index]
    return out.assign(trend=trend, size=_steady(size.to_numpy()), both=_steady((trend * size).to_numpy()))
