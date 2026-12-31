"""
Every daily value the project can offer a model: 40 columns, one row per day.

    candles     shape of the last 1, 7 and 30 days (12)
    indicators  12 technical indicators
    ranges      average price range of the last 1, 7 and 30 days (3)
    bounds      expected high and low of the next day (2)
    price       close relative to its 30-day average (1)
    news        headline mood and disagreement (2)
    markets     Ether, Nasdaq, the dollar and the VIX (4)
    futures     funding rate, last day and last 7 days (2): what traders betting
                on a rise pay those betting on a fall
    calendar    the next day's place in the week (2)

Row t uses only what was known at the close of day t (midnight UTC).
"""

import numpy as np
import pandas as pd
import requests

import config
from indicators import compute_indicators, more_indicators
from price_bounds import forecast_bounds
from range_verdict import SPANS, candle_shapes, log_range

MARKETS = {"ether": "ETH-USD", "nasdaq": "^IXIC", "dollar": "DX-Y.NYB", "vix": "^VIX"}
RANGES = [f"range_{days}d" for days in SPANS]
PRICE_WINDOW = 30
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
FUNDING_START = "2019-09-10"


def daily_funding(times: pd.Series, rates: pd.Series) -> pd.Series:
    """Total funding per UTC day.  It is paid at 00:00, 08:00 and 16:00."""
    # Stamps are a few milliseconds off, which can put midnight on the day before.
    return rates.groupby(times.dt.round("h").dt.normalize()).sum()


def build_pool(
    candles: pd.DataFrame, news: pd.DataFrame, markets: pd.DataFrame, funding: pd.Series
) -> pd.DataFrame:
    """The 40 values for each day of *news*.  *candles* must start well before it."""
    days, close = candles.index, candles["Close"]
    bounds = forecast_bounds(candles)
    # US markets are shut at weekends: carry Friday forward.  They close before
    # midnight UTC, so a day's own close is known in time.
    markets = markets.reindex(days.union(markets.index)).ffill().reindex(days)
    funding = funding.reindex(days)
    weekday = 2 * np.pi * ((days.dayofweek + 1) % 7) / 7  # Of the day being predicted.

    ranges = log_range(candles)
    pool = pd.concat([
        candle_shapes(candles),
        compute_indicators(candles),
        more_indicators(candles),
        pd.DataFrame({name: ranges.rolling(span).mean() for name, span in zip(RANGES, SPANS)}),
        pd.DataFrame({
            "expected_high": np.log(bounds["high"] / close),
            "expected_low": np.log(bounds["low"] / close),
            "price_vs_30d": np.log(close / close.rolling(PRICE_WINDOW).mean()),
            "ether_change": np.log(markets["ether"]).diff(),
            "nasdaq_change": np.log(markets["nasdaq"]).diff(),
            "dollar_change": np.log(markets["dollar"]).diff(),
            "vix": np.log(markets["vix"]),
            "funding_1d": funding,
            "funding_7d": funding.rolling(7).mean(),
            "weekday_sin": np.sin(weekday),
            "weekday_cos": np.cos(weekday),
        }, index=days),
    ], axis=1).loc[news.index]
    pool["news_mood"] = news["sentiment_mean"]
    pool["news_disagreement"] = news["sentiment_disagreement"]
    if pool.isna().any().any():
        raise ValueError(f"Missing values in: {', '.join(pool.columns[pool.isna().any()])}")
    return pool


def fetch_funding(end: pd.Timestamp) -> pd.Series:
    """Bitcoin futures funding from Binance's public history."""
    start, pages = int(pd.Timestamp(FUNDING_START).timestamp() * 1000), []
    while start < end.timestamp() * 1000:
        reply = requests.get(
            FUNDING_URL, params={"symbol": "BTCUSDT", "limit": 1000, "startTime": start}, timeout=20)
        reply.raise_for_status()
        page = reply.json()
        if not page:
            break
        pages += page
        start = page[-1]["fundingTime"] + 1
    raw = pd.DataFrame(pages)
    return daily_funding(pd.to_datetime(raw["fundingTime"], unit="ms"), raw["fundingRate"].astype(float))


def fetch_markets(end: pd.Timestamp) -> pd.DataFrame:
    from data_fetcher import _download_ticker

    closes = {}
    for name, ticker in MARKETS.items():
        prices = _download_ticker(ticker, FUNDING_START, str((end + pd.Timedelta(days=1)).date()), "1d")
        if prices is None:
            raise ValueError(f"No prices for {ticker}.")
        closes[name] = prices["Close"]
    return pd.DataFrame(closes)


def load_pool() -> tuple[pd.DataFrame, pd.DataFrame]:
    """All Bitcoin candles, and the pool for the days the stored news covers."""
    from range_verdict import load_candles
    from sentiment_features import news_candles

    candles = load_candles()
    covered, news = news_candles(candles.loc[config.DEFAULT_START_DATE:])
    end = covered.index[-1]
    return candles, build_pool(candles, news, fetch_markets(end), fetch_funding(end))
