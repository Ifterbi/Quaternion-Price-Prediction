"""
Bitcoin headline store.

Keeps up to ``NEWS_MAX_PER_DAY`` headlines per UTC day in SQLite, spread across
news sites, for the sentiment analyser to score.

Days are UTC because daily BTC candles close at midnight UTC: a headline filed
under day D was published before day D's close, so it can be used to predict the
close of D+1 without seeing the future.

    python news_fetcher.py            # import the dataset, then show coverage
    python news_fetcher.py --status   # show coverage only
"""

import argparse
import hashlib
import html
import os
import sqlite3
from contextlib import closing

import numpy as np
import pandas as pd

from config import NEWS_DATASET_PATH, NEWS_DB_PATH, NEWS_MAX_PER_DAY

DATASET_TIMEZONE = "Asia/Tehran"
"""The CoinDesk dataset's ``published_on`` has no timezone, but it is Iran local
time (UTC+3:30, or +4:30 in summer until 2022), not UTC.  Verified against the
publish times on the original article pages."""

BITCOIN_PATTERN = r"bitcoin|\bbtc(?:usdt?)?\b"
OTHER_COIN_PATTERN = r"\bbitcoin[ -](?:cash(?! app)|sv|gold|diamond)\b"
"""Separate coins whose names contain 'Bitcoin'."""

COLUMNS = ["published_at", "day", "source", "title", "title_key", "url"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS headlines (
    id           INTEGER PRIMARY KEY,
    published_at TEXT NOT NULL,   -- UTC, e.g. 2024-01-10T21:03:00Z
    day          TEXT NOT NULL,   -- UTC date of published_at
    source       TEXT NOT NULL,
    title        TEXT NOT NULL,
    title_key    TEXT NOT NULL,   -- lower-case words only, for spotting repeats
    url          TEXT,
    UNIQUE (day, title_key)
)
"""


def connect(path: str = NEWS_DB_PATH) -> sqlite3.Connection:
    """Open the headline database, creating it if needed."""
    conn = sqlite3.connect(path)
    conn.execute(SCHEMA)
    return conn


def mentions_bitcoin(titles: pd.Series) -> pd.Series:
    """True where a title names Bitcoin itself, not only a coin like Bitcoin Cash."""
    rest = titles.str.replace(OTHER_COIN_PATTERN, " ", case=False, regex=True)
    return rest.str.contains(BITCOIN_PATTERN, case=False, regex=True)


def clean_headlines(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Turn raw articles into storable Bitcoin headlines.

    ``raw`` needs ``published_at`` (timezone-aware), ``source``, ``title`` and
    ``url``.  Rows with no usable time, source or title are dropped.
    """
    if getattr(raw["published_at"].dtype, "tz", None) is None:
        raise ValueError("published_at must be timezone-aware")

    df = raw.dropna(subset=["published_at", "source", "title"]).copy()
    df["title"] = (
        df["title"].map(html.unescape).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    df = df[mentions_bitcoin(df["title"])].copy()
    utc = df["published_at"].dt.tz_convert("UTC")
    df["published_at"] = utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    df["day"] = utc.dt.strftime("%Y-%m-%d")
    df["title_key"] = (
        df["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
    )
    df["url"] = df["url"].astype(object).where(df["url"].notna(), None)
    return df[COLUMNS]


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def select_headlines(df: pd.DataFrame, limit: int = NEWS_MAX_PER_DAY) -> pd.DataFrame:
    """
    Pick up to ``limit`` headlines per day, spread evenly across sites.

    Every site gets one headline before any site gets a second, and so on.  The
    order of sites, and of headlines within a site, comes from a hash: it is
    repeatable and favours no site or time of day.
    """
    df = df.sort_values(["published_at", "source"], kind="stable")
    df = df.drop_duplicates(["day", "title_key"])
    df = df.assign(
        _title=df["title_key"].map(_hash),
        _site=(df["day"] + "|" + df["source"]).map(_hash),
    ).sort_values("_title")
    df["_turn"] = df.groupby(["day", "source"]).cumcount()
    df = df.sort_values(["day", "_turn", "_site"]).groupby("day").head(limit)
    return df.sort_values(["published_at", "title_key"])[COLUMNS].reset_index(drop=True)


def save_headlines(
    conn: sqlite3.Connection, headlines: pd.DataFrame, limit: int = NEWS_MAX_PER_DAY
) -> None:
    """
    Merge cleaned headlines into the store, re-picking each affected day.

    Safe to repeat.  Headlines that stay picked keep their ``id``.
    """
    days = set(headlines["day"])
    stored = pd.read_sql_query(f"SELECT {', '.join(COLUMNS)} FROM headlines", conn)
    stored = stored[stored["day"].isin(days)]
    frames = [f for f in (stored, headlines[COLUMNS]) if len(f)]
    if not frames:
        return
    picked = select_headlines(pd.concat(frames), limit)

    keep = set(zip(picked["day"], picked["title_key"]))
    dropped = [k for k in zip(stored["day"], stored["title_key"]) if k not in keep]
    with conn:
        conn.executemany("DELETE FROM headlines WHERE day = ? AND title_key = ?", dropped)
        conn.executemany(
            f"""INSERT INTO headlines ({', '.join(COLUMNS)}) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT (day, title_key) DO UPDATE SET
                    published_at = excluded.published_at, source = excluded.source,
                    title = excluded.title, url = excluded.url""",
            picked.itertuples(index=False, name=None),
        )


def read_coindesk_dataset(path: str = NEWS_DATASET_PATH) -> pd.DataFrame:
    """Read the CoinDesk CSV and convert its Iran-local times to real timestamps."""
    df = pd.read_csv(path, usecols=["published_on", "title", "url", "source"], dtype=str)
    local = pd.to_datetime(df.pop("published_on"), errors="coerce", format="mixed")
    # When clocks go back, one local hour happens twice.  Taking the second
    # (later) one means a headline is never stored as earlier than it was.
    df["published_at"] = local.dt.tz_localize(
        DATASET_TIMEZONE,
        ambiguous=np.zeros(len(local), dtype=bool),
        nonexistent="shift_forward",
    )
    return df


def load_headlines(
    start: str | None = None, end: str | None = None, path: str = NEWS_DB_PATH
) -> pd.DataFrame:
    """Stored headlines between two UTC days (inclusive), oldest first."""
    with closing(connect(path)) as conn:
        df = pd.read_sql_query(
            """SELECT id, published_at, day, source, title, url FROM headlines
               WHERE day >= ? AND day <= ? ORDER BY published_at, id""",
            conn,
            params=(start or "0000-00-00", end or "9999-99-99"),
        )
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    return df


def daily_coverage(path: str = NEWS_DB_PATH) -> pd.DataFrame:
    """Headlines and distinct sites per day, with days that have no news as 0."""
    df = load_headlines(path=path)
    out = df.groupby("day").agg(headlines=("id", "size"), sites=("source", "nunique"))
    out.index = pd.to_datetime(out.index)
    if len(out):
        out = out.reindex(pd.date_range(out.index[0], out.index[-1]), fill_value=0)
    return out


def print_coverage(path: str = NEWS_DB_PATH) -> None:
    cov = daily_coverage(path)
    if cov.empty:
        print("No headlines stored yet.")
        return
    print(
        f"{cov['headlines'].sum():,} headlines, {len(cov):,} days, "
        f"{cov.index[0]:%Y-%m-%d} to {cov.index[-1]:%Y-%m-%d} (UTC)"
    )
    print(f"{'Year':<6}{'Days':>6}{'Median/day':>12}{'Sites/day':>11}{'Under 3':>9}{'None':>6}")
    for year, g in cov.groupby(cov.index.year):
        n = g["headlines"]
        print(
            f"{year:<6}{len(g):>6}{n.median():>12.0f}{g['sites'].median():>11.0f}"
            f"{(n < 3).sum():>9}{(n == 0).sum():>6}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Store Bitcoin headlines in SQLite.")
    parser.add_argument("--dataset", default=NEWS_DATASET_PATH, help="CoinDesk CSV to import")
    parser.add_argument("--status", action="store_true", help="show coverage without importing")
    args = parser.parse_args()

    if not args.status:
        if not os.path.exists(args.dataset):
            parser.error(f"dataset not found: {args.dataset} (see README.md)")
        raw = read_coindesk_dataset(args.dataset)
        headlines = clean_headlines(raw)
        print(f"Read {len(raw):,} articles, {len(headlines):,} with Bitcoin in the title.")
        with closing(connect()) as conn:
            save_headlines(conn, headlines)
    print_coverage()


if __name__ == "__main__":
    main()
