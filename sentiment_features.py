"""
Daily sentiment features, one row per price candle.

    sentiment_mean          the day's mood, -1 to 1, pulled towards 0 on thin days
    sentiment_disagreement  how much the day's headlines conflict, 0 to 1
    has_news                1 if any headline was scored, else 0

A row for day D uses only headlines that were public before day D's close, so it
can be used to predict the close of D+1.  Some sites stamp articles up to five
hours early.  To be safe, headlines stamped in the last ``NEWS_SAFETY_HOURS`` of
a day count towards the next day.

    python sentiment_features.py    # yearly summary
"""

import logging
from contextlib import closing

import numpy as np
import pandas as pd

from config import NEWS_DB_PATH, NEWS_SAFETY_HOURS, SENTIMENT_SHRINKAGE
from news_fetcher import connect, load_headlines
from sentiment_analyzer import load_scores

logger = logging.getLogger(__name__)

SENTIMENT_FEATURES = ["sentiment_mean", "sentiment_disagreement", "has_news"]


def usable_day(published_at: pd.Series) -> pd.Series:
    """First UTC day (YYYY-MM-DD) whose features may use each headline."""
    if getattr(published_at.dtype, "tz", None) is None:
        raise ValueError("published_at must be timezone-aware")
    latest_true_time = published_at.dt.tz_convert("UTC") + pd.Timedelta(hours=NEWS_SAFETY_HOURS)
    return latest_true_time.dt.strftime("%Y-%m-%d")


def daily_sentiment(headlines: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Features for each day in ``days``, in the same order.

    ``headlines`` needs ``published_at`` (timezone-aware) and ``sentiment``.
    Each row depends only on that day's own headlines, never on other days.
    """
    scores = headlines["sentiment"].groupby(usable_day(headlines["published_at"]))
    n = scores.size()
    # Acts like SENTIMENT_SHRINKAGE extra neutral headlines a day: a couple of
    # articles barely move the average, a busy day keeps most of it.
    weight = 1 / (n + SENTIMENT_SHRINKAGE)
    out = pd.DataFrame(
        {
            "sentiment_mean": scores.sum() * weight,
            "sentiment_disagreement": np.sqrt(scores.var(ddof=0).clip(lower=0) * n * weight),
            "has_news": 1.0,
        }
    )
    out = out.reindex(days.strftime("%Y-%m-%d")).fillna(0.0)
    out.index = days
    return out[SENTIMENT_FEATURES]


def load_daily_sentiment(days: pd.DatetimeIndex, path: str = NEWS_DB_PATH) -> pd.DataFrame:
    """Features for each candle date in ``days``, from the stored scores."""
    headlines = load_headlines(path=path)
    with closing(connect(path)) as conn:
        merged = headlines.merge(load_scores(conn), on="title", how="left")
    unscored = int(merged["sentiment"].isna().sum())
    if unscored:
        logger.warning(
            "%d of %d headlines have no score yet and are left out. "
            "Run: python sentiment_analyzer.py", unscored, len(merged),
        )
    return daily_sentiment(merged.dropna(subset=["sentiment"]), days)


def headlines_for_day(day: str, path: str = NEWS_DB_PATH) -> pd.DataFrame:
    """
    The headlines behind one day's mood, newest first, with their scores.

    ``sentiment`` is NaN for a headline that has not been scored.
    """
    day_before = str((pd.Timestamp(day) - pd.Timedelta(days=1)).date())
    headlines = load_headlines(day_before, day, path)
    headlines = headlines[usable_day(headlines["published_at"]) == day]
    with closing(connect(path)) as conn:
        merged = headlines.merge(load_scores(conn), on="title", how="left")
    return merged.sort_values("published_at", ascending=False, ignore_index=True)


def news_candles(
    candles: pd.DataFrame, path: str = NEWS_DB_PATH
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    The candles that the stored news fully covers, and their sentiment features.

    Outside that period "no headlines" only means none were collected, so a
    sentiment model must not be trained or tested there.
    """
    headlines = load_headlines(path=path)
    if headlines.empty:
        raise ValueError("No headlines stored yet. Run: python news_fetcher.py")
    used = pd.to_datetime(usable_day(headlines["published_at"]))
    # The first and last days were probably only partly collected.
    one_day = pd.Timedelta(days=1)
    first, last = used.min() + one_day, used.max() - one_day
    days = pd.to_datetime(candles.index.strftime("%Y-%m-%d"))
    covered = candles[(days >= first) & (days <= last)]
    if covered.empty:
        raise ValueError(f"The stored news covers {first:%Y-%m-%d} to {last:%Y-%m-%d} only.")
    features = load_daily_sentiment(covered.index, path)
    if not features["has_news"].any():
        raise ValueError("No headlines are scored yet. Run: python sentiment_analyzer.py")
    return covered, features


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    headlines = load_headlines()
    if headlines.empty:
        print("No headlines stored yet. Run: python news_fetcher.py")
        return
    used = pd.to_datetime(usable_day(headlines["published_at"]))
    features = load_daily_sentiment(pd.date_range(used.min(), used.max()))
    summary = features.groupby(features.index.year).agg(
        days=("has_news", "size"),
        days_with_news=("has_news", "sum"),
        average_mood=("sentiment_mean", "mean"),
        lowest=("sentiment_mean", "min"),
        highest=("sentiment_mean", "max"),
        disagreement=("sentiment_disagreement", "mean"),
    )
    print(summary.astype({"days_with_news": int}).round(3).to_string())


if __name__ == "__main__":
    main()
