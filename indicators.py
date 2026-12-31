"""
Four technical indicators that each say something different.

    rsi     RSI(14): direction and momentum, 0 to 100
    adx     ADX(14): how strong the trend is, whichever way it goes, 0 to 100
    atr     ATR(14) as a share of the close: volatility
    volume  volume relative to its 20-day average (log)

Picked from 12 common ones on data before 2019, one per family, for the least
overlap: no pair is correlated by more than 0.3.  MACD and Bollinger %B, for
example, are both at least 0.9 correlated with RSI.
"""

import numpy as np
import pandas as pd

INDICATORS = ["rsi", "adx", "atr", "volume"]
PERIOD = 14
VOLUME_WINDOW = 20
WARM_UP = 100  # Rows before the smoothed values have settled.


def _smooth(values: pd.Series) -> pd.Series:
    """Wilder's moving average."""
    return values.ewm(alpha=1 / PERIOD, adjust=False, min_periods=PERIOD).mean()


def compute_indicators(candles: pd.DataFrame) -> pd.DataFrame:
    """The four indicators per day.  Row t uses only days up to and including t."""
    high, low, close, volume = (candles[c].astype(float) for c in ("High", "Low", "Close", "Volume"))
    before = close.shift(1)

    change = close.diff()
    gain, loss = _smooth(change.clip(lower=0)), _smooth(-change.clip(upper=0))

    true_range = pd.concat([high - low, (high - before).abs(), (low - before).abs()], axis=1).max(axis=1)
    average_range = _smooth(true_range)

    rise, fall = high.diff(), -low.diff()
    plus = _smooth(rise.where((rise > fall) & (rise > 0), 0.0)) / average_range
    minus = _smooth(fall.where((fall > rise) & (fall > 0), 0.0)) / average_range

    return pd.DataFrame({
        "rsi": 100 * gain / (gain + loss),
        "adx": 100 * _smooth((plus - minus).abs() / (plus + minus)),
        "atr": average_range / close,
        "volume": np.log(volume / volume.rolling(VOLUME_WINDOW).mean()),
    })[INDICATORS]


def more_indicators(candles: pd.DataFrame) -> pd.DataFrame:
    """Eight more common indicators.  They overlap a lot with the four above."""
    high, low, close, volume = (candles[c].astype(float) for c in ("High", "Low", "Close", "Volume"))
    ema = lambda values, days: values.ewm(span=days, adjust=False, min_periods=days).mean()
    average_range = compute_indicators(candles)["atr"] * close

    macd = ema(close, 12) - ema(close, 26)
    middle, spread = close.rolling(20).mean(), close.rolling(20).std()
    lowest, highest = low.rolling(PERIOD).min(), high.rolling(PERIOD).max()
    typical = (high + low + close) / 3
    flow = typical * volume
    inflow = flow.where(typical.diff() > 0, 0.0).rolling(PERIOD).sum()
    outflow = flow.where(typical.diff() < 0, 0.0).rolling(PERIOD).sum()
    pressure = (2 * close - high - low) / (high - low) * volume

    return pd.DataFrame({
        "macd": macd / average_range,
        "macd_histogram": (macd - ema(macd, 9)) / average_range,
        "ema50_gap": np.log(close / ema(close, 50)),
        "stochastic": (close - lowest) / (highest - lowest),
        "bollinger_position": (close - middle) / (2 * spread),
        "bollinger_width": 4 * spread / middle,
        "chaikin_money_flow": pressure.rolling(20).sum() / volume.rolling(20).sum(),
        "money_flow_index": 100 * inflow / (inflow + outflow),
    })
