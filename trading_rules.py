"""
Well-known trading rules, each turned into a daily position.

A position is 1 (hold the asset), 0 (hold cash) or -1 (bet on a fall).  Row t is
decided at that day's close from days up to and including t, and earns the next
day's return.  The settings are the usual ones and were not tuned.

The studies behind momentum, the 52-week high and reversal rank many stocks
against each other.  Here each rule looks at one asset on its own; see
rules_verdict.py for a test that ranks.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from indicators import compute_indicators

NEAR_HIGH = 0.9  # "Close to the 52-week high" means within 10% of it.
COST = 0.001  # Of the money moved, for every full switch.
WIPED_OUT = -0.9999  # A bet on a fall can't lose more than everything.
RETRACEMENTS = [0.382, 0.5, 0.618]


@dataclass(frozen=True)
class Rule:
    key: str
    name: str
    reading: str   # When it holds the asset.
    evidence: str  # What the research says, from the notes listed in the README.
    lines: list = field(default_factory=list)  # Columns of compute_lines() to draw.


_AVERAGES = "Heavily studied, but the best older rules stopped predicting returns after 1987. The 200-day is close to the 10-month filter."
_REVERSAL = "Well documented for stocks, but trading costs may exceed the profit."
_POPULAR = "A popular convention, without strong evidence for these exact settings."

RULES = [
    Rule("momentum", "12-month momentum", "Holds after a rise over the past year, leaving out the latest month. Checked monthly.",
         "The most widely repeated finding, for ranking many stocks against each other. It can crash sharply."),
    Rule("high_52w", "52-week high", "Holds while the price is within 10% of its 52-week high.",
         "Beat past returns as a predictor in the original US study, but has been repeated less often.", ["52-week high"]),
    Rule("trend_10m", "10-month trend filter", "Holds above the 10-month average. Checked monthly.",
         "More useful for cutting losses than for raising returns.", ["10-month average"]),
    Rule("trend_12m", "12-month trend, long and short", "Holds after a rise over the past year and bets on a fall after a drop. Checked monthly.",
         "Strong original results across futures, but a 2020 re-test found little evidence for single assets."),
    Rule("reversal_1w", "1-week reversal", "Holds after a week in which the price fell. Checked weekly.", _REVERSAL),
    Rule("reversal_1m", "1-month reversal", "Holds after a month in which the price fell. Checked monthly.", _REVERSAL),
    Rule("ma_50", "50-day average", "Holds above the 50-day average.", _AVERAGES, ["50-day average"]),
    Rule("ma_150", "150-day average", "Holds above the 150-day average.", _AVERAGES, ["150-day average"]),
    Rule("ma_200", "200-day average", "Holds above the 200-day average.", _AVERAGES, ["200-day average"]),
    Rule("rsi", "RSI 14", "Buys when RSI drops below 30 and sells when it passes 70.", _POPULAR),
    Rule("macd", "MACD 12/26/9", "Holds while MACD is above its signal line.", _POPULAR),
    Rule("bollinger", "Bollinger 20/2", "Buys below the lower band and sells above the upper one.", _POPULAR,
         ["Upper band", "Lower band"]),
    Rule("fibonacci", "Fibonacci levels", "Holds in a yearly upswing that has given back less than 61.8% of its rise.",
         "Popular with traders. No research was looked up for this one.", [f"{r * 100:g}% level" for r in RETRACEMENTS]),
]
KEYS = [rule.key for rule in RULES]

# Twelve values for the quaternion model, in fours: slow, medium, fast.
VALUES = [
    "momentum", "high_52w", "trend_10m", "trend_12m",
    "ma_50", "ma_150", "ma_200", "fibonacci",
    "return_1w", "return_1m", "rsi_macd", "bollinger",
]


# One number per idea, for the biquaternion model.  The first four are its real
# part, the last four its imaginary part.
EIGHT = ["momentum", "high_52w", "trend_10m", "trend_12m", "reversal", "averages", "popular", "fibonacci"]


def year_length(index: pd.DatetimeIndex) -> int:
    """Rows per year: coins trade every day, shares only on weekdays."""
    return 365 if (index.dayofweek >= 5).any() else 252


def _measure(candles: pd.DataFrame) -> dict:
    """Everything the rules, lines and model values are made from."""
    close, high, low = (candles[c].astype(float) for c in ("Close", "High", "Low"))
    year = year_length(candles.index)
    month, week = round(year / 12), round(year / 52)
    ema = lambda values, days: values.ewm(span=days, adjust=False, min_periods=days).mean()
    macd = ema(close, 12) - ema(close, 26)
    top, bottom = high.rolling(year).max(), low.rolling(year).min()
    return {
        "close": close, "month": month, "week": week, "top": top, "bottom": bottom,
        "momentum": close.shift(month) / close.shift(year) - 1,
        "year_return": close / close.shift(year) - 1,
        "month_return": close / close.shift(month) - 1,
        "week_return": close / close.shift(week) - 1,
        "average": {days: close.rolling(days).mean() for days in (20, 50, 150, 200)},
        "average_10m": close.rolling(round(year * 10 / 12)).mean(),
        "spread": close.rolling(20).std(),
        "rsi": compute_indicators(candles)["rsi"],
        "macd": macd, "macd_signal": ema(macd, 9),
        # Rows since the year's high and low: an upswing has the high last.
        "since_top": year - 1 - high.rolling(year).apply(np.argmax, raw=True),
        "since_bottom": year - 1 - low.rolling(year).apply(np.argmin, raw=True),
    }


def _when(condition: pd.Series, *needs: pd.Series, short: bool = False) -> pd.Series:
    """1 where *condition* holds, else 0 (or -1), NaN until all *needs* are known."""
    known = pd.concat(needs, axis=1).notna().all(axis=1)
    return pd.Series(np.where(condition, 1.0, -1.0 if short else 0.0), index=condition.index).where(known)


def _checked(position: pd.Series, by: str) -> pd.Series:
    """Change *position* only at the close of the first trading day of each month or week."""
    period = position.index.to_period("M" if by == "month" else "W")
    return position.where(period != np.roll(period, 1)).ffill()


def _between(buy: pd.Series, sell: pd.Series, known: pd.Series) -> pd.Series:
    """From each buy until the next sell.  Starts in cash."""
    position = pd.Series(np.where(buy, 1.0, np.where(sell, 0.0, np.nan)), index=buy.index)
    return position.ffill().fillna(0.0).where(known.notna())


def _crossing(value: pd.Series, enter, leave, known: pd.Series) -> pd.Series:
    """Hold from when *value* passes *enter* until it is back at *leave* or below."""
    return _between(value > enter, value <= leave, known)


# The usual settings.  tune_rules.py looks for better ones.
SETTINGS = {
    "momentum": {"rise": 0.0},
    "high_52w": {"near": NEAR_HIGH},
    "trend_10m": {"margin": 0.0},
    "trend_12m": {"rise": 0.0},
    "reversal_1w": {"drop": 0.0},
    "reversal_1m": {"drop": 0.0},
    "ma_50": {"margin": 0.0},
    "ma_150": {"margin": 0.0},
    "ma_200": {"margin": 0.0},
    "rsi": {"buy": 30, "sell": 70},
    "macd": {"margin": 0.0},
    "bollinger": {"buy": -2.0, "sell": 2.0},
    "fibonacci": {"level": RETRACEMENTS[-1]},
}


def rule_position(key: str, m: dict, **settings) -> pd.Series:
    """Daily position of one rule.  *m* comes from _measure(); *settings* replace SETTINGS.

    A margin makes an average harder to cross both ways: buy that far above it,
    and sell that far below.
    """
    s = {**SETTINGS[key], **settings}
    close, spread = m["close"], m["spread"]
    if key == "momentum":
        return _checked(_when(m["momentum"] > s["rise"], m["momentum"]), "month")
    if key == "high_52w":
        return _when(close >= s["near"] * m["top"], m["top"])
    if key == "trend_10m":
        average = m["average_10m"]
        return _checked(_crossing(close / average - 1, s["margin"], -s["margin"], average), "month")
    if key == "trend_12m":  # Bets on a fall only after a drop of the same size.
        change = m["year_return"]
        side = _when(change > s["rise"], change) - _when(change <= -s["rise"], change)
        return _checked(side, "month")
    if key in ("reversal_1w", "reversal_1m"):
        period = "week" if key == "reversal_1w" else "month"
        change = m[f"{period}_return"]
        return _checked(_when(change < -s["drop"], change), period)
    if key.startswith("ma_"):
        average = m["average"][int(key[3:])]
        return _crossing(close / average - 1, s["margin"], -s["margin"], average)
    if key == "rsi":
        return _between(m["rsi"] < s["buy"], m["rsi"] > s["sell"], m["rsi"])
    if key == "macd":  # The margin is in 20-day price spreads, to suit any price.
        gap = (m["macd"] - m["macd_signal"]) / spread
        return _crossing(gap, s["margin"], -s["margin"], m["macd_signal"])
    if key == "bollinger":
        place = (close - m["average"][20]) / spread
        return _between(place < s["buy"], place > s["sell"], spread)
    if key == "fibonacci":
        keep = m["top"] - s["level"] * (m["top"] - m["bottom"])
        return _when((m["since_top"] < m["since_bottom"]) & (close > keep), m["top"])
    raise ValueError(f"Unknown rule: {key}")


def compute_positions(candles: pd.DataFrame) -> pd.DataFrame:
    """One column per rule: 1, 0 or -1, and NaN until there is enough history."""
    m = _measure(candles)
    return pd.DataFrame({key: rule_position(key, m) for key in KEYS})


def compute_lines(candles: pd.DataFrame) -> pd.DataFrame:
    """Prices to draw on the chart for the rules that have them."""
    m = _measure(candles)
    middle, spread = m["average"][20], m["spread"]
    return pd.DataFrame({
        "52-week high": m["top"], "10-month average": m["average_10m"],
        **{f"{d}-day average": m["average"][d] for d in (50, 150, 200)},
        "Upper band": middle + 2 * spread, "Lower band": middle - 2 * spread,
        **{f"{r * 100:g}% level": m["top"] - r * (m["top"] - m["bottom"]) for r in RETRACEMENTS},
    })


def compute_values(candles: pd.DataFrame) -> pd.DataFrame:
    """The numbers behind the rules, for the quaternion model."""
    m = _measure(candles)
    close = m["close"]
    return pd.DataFrame({
        "momentum": np.log1p(m["momentum"]),
        "high_52w": np.log(close / m["top"]),
        "trend_10m": np.log(close / m["average_10m"]),
        "trend_12m": np.log1p(m["year_return"]),
        **{f"ma_{d}": np.log(close / m["average"][d]) for d in (50, 150, 200)},
        "fibonacci": (close - m["bottom"]) / (m["top"] - m["bottom"]) * np.where(m["since_top"] < m["since_bottom"], 1, -1),
        "return_1w": np.log1p(m["week_return"]),
        "return_1m": np.log1p(m["month_return"]),
        # RSI and MACD are 0.9 correlated, so they share one place.
        "rsi_macd": (m["rsi"] - 50) / 50 + (m["macd"] - m["macd_signal"]) / m["spread"],
        "bollinger": (close - m["average"][20]) / (2 * m["spread"]),
    })[VALUES]


def compute_eight(candles: pd.DataFrame) -> pd.DataFrame:
    """One value per idea: rules that are versions of one idea are averaged."""
    v = compute_values(candles)
    return v[["momentum", "high_52w", "trend_10m", "trend_12m", "fibonacci"]].assign(
        reversal=(v["return_1w"] + v["return_1m"]) / 2,
        averages=(v["ma_50"] + v["ma_150"] + v["ma_200"]) / 3,
        popular=(v["rsi_macd"] + v["bollinger"]) / 2,
    )[EIGHT]


def compute_vote(candles: pd.DataFrame) -> pd.Series:
    """What the eight ideas say together, from -1 (all out) to 1 (all holding)."""
    p = compute_positions(candles) * 2 - 1
    p["trend_12m"] = (p["trend_12m"] + 1) / 2  # Already -1 or 1.
    return pd.DataFrame({
        **{k: p[k] for k in ("momentum", "high_52w", "trend_10m", "trend_12m", "fibonacci")},
        "reversal": p[["reversal_1w", "reversal_1m"]].mean(axis=1, skipna=False),
        "averages": p[["ma_50", "ma_150", "ma_200"]].mean(axis=1, skipna=False),
        "popular": p[["rsi", "macd", "bollinger"]].mean(axis=1, skipna=False),
    }).mean(axis=1, skipna=False)


def daily_profit(position: np.ndarray, next_return: np.ndarray, cost: float = COST) -> np.ndarray:
    """Daily return of a rule, paying *cost* for every full switch.  Starts in cash."""
    profit = position * next_return - cost * np.abs(np.diff(position, prepend=0))
    return np.maximum(profit, WIPED_OUT)


def yearly_figures(profit: np.ndarray, year: int) -> dict:
    """Yearly return, Sharpe ratio and worst fall of daily returns, *year* of them per year."""
    value = np.cumprod(1 + profit)
    peak = np.maximum.accumulate(np.maximum(value, 1))
    return {
        "yearly_return": (value[-1] ** (year / len(profit)) - 1) * 100,
        "sharpe": profit.mean() / profit.std() * year ** 0.5 if profit.std() else 0.0,
        "worst_fall": (value / peak - 1).min() * 100,
    }
