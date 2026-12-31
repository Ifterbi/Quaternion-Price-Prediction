"""
A log of "panic drops" in coins, and of what the price did afterwards.

long_patterns.py suggested that coins do better than usual after a panic drop, but
old prices have been searched too often to prove it.  So the rule was fixed on
30 December 2026, and only signals from the next day on count.  This is a record of
a test.  It is not trading advice.

The rule, for 17 coins, on daily closing prices:

- Volatility jumps: the 20-day spread of daily log returns rises above 1.5 times
  its median over the past 365 days.
- The close drops below the lower Bollinger band: 2 spreads under the 20-day average.
- A signal is the day the second of these happens, within 30 days of the first.
- A coin gives no new signal for 180 days after its last one.

Each signal gets the price after 30, 90 and 180 days.  It is judged once, on the
180-day moves, when ten separate moments are complete.  Signals in any coins less
than 180 days after a moment began belong to that moment.  The rule works if the
coins did better than their own average over the same years, and fewer than 5% of
slides of the signal dates do as well.

Do not change the rule: that would restart the test.  It stands on its own here so
that changes elsewhere in the project cannot alter it.

    python panic_log.py     # Any time.  It catches up on whatever it missed.
"""

import os
import sys

import numpy as np
import pandas as pd

from progress import track

STARTS = pd.Timestamp("2026-12-31")
COINS = [f"{c}-USD" for c in ("BTC", "ETH", "LTC", "XRP", "BNB", "ADA", "DOGE", "BCH", "XLM", "TRX", "LINK", "ETC",
                              "XMR", "DASH", "ZEC", "EOS", "NEO")]
SPREAD_DAYS, USUAL_DAYS, JUMP, BAND = 20, 365, 1.5, 2.0
APART = 30
WAIT = 180
LATER = [30, 90, 180]
MOMENTS_NEEDED = 10

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panic_log.csv")
COLUMNS = ["coin", "signal_date", "price", "counts", "recorded_on", *(f"price_{d}d" for d in LATER)]


def finished(close: pd.Series, today: pd.Timestamp) -> pd.Series:
    """Prices of finished days, up to the first day that is missing lately.

    The price source is sometimes a day or two late.  A signal worked out around
    such a hole could change once it is filled.
    """
    close = close[close.index < today]
    late = close.index.to_series().diff().dt.days.iloc[-USUAL_DAYS:] > 1
    recent_hole = late & (late.index > today - pd.Timedelta(days=30))
    return close[close.index < recent_hole.idxmax()] if recent_hole.any() else close


def find_signals(close: pd.Series) -> pd.DatetimeIndex:
    """Every day on which the second of the two events happens."""
    spread = np.log(close).diff().rolling(SPREAD_DAYS).std()
    usual = spread.rolling(USUAL_DAYS).median()
    band = close.rolling(SPREAD_DAYS).mean() - BAND * close.rolling(SPREAD_DAYS).std()
    known = usual.notna() & usual.shift(1).notna()
    starts = lambda now: now & ~now.shift(1, fill_value=True) & known
    jump, drop = starts(spread / usual > JUMP), starts(close < band)
    lately = lambda event: event.astype(int).rolling(APART, min_periods=1).max() > 0
    return close.index[(jump & lately(drop)) | (drop & lately(jump))]


def spaced(dates, last=None) -> list[pd.Timestamp]:
    """*dates* without those less than ``WAIT`` days after the one kept before."""
    kept = []
    for date in dates:
        if last is None or (date - last).days >= WAIT:
            kept.append(date)
            last = date
    return kept


def _table(rows) -> pd.DataFrame:
    """A log with real dates, also when it is empty."""
    log = pd.DataFrame(rows, columns=COLUMNS)
    return log.assign(**{c: pd.to_datetime(log[c]) for c in ("signal_date", "recorded_on")})


def read(path: str = PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return _table([])
    log = pd.read_csv(path, float_precision="round_trip")  # The default can alter the last digit.
    if list(log) != COLUMNS:
        raise ValueError(f"{path} does not look like the panic log, so it was left alone.")
    return _table(log)


def write(log: pd.DataFrame, path: str = PATH) -> None:
    """Replace the file in one step, so a crash can't leave half of it."""
    log.to_csv(path + ".new", index=False, date_format="%Y-%m-%d")
    os.replace(path + ".new", path)


def update(log: pd.DataFrame, closes: dict[str, pd.Series], today: pd.Timestamp) -> pd.DataFrame:
    """Add new signals and fill in later prices.  What is already logged never changes."""
    rows = log.to_dict("records")
    for coin, close in closes.items():
        mine = [r for r in rows if r["coin"] == coin]
        signals = find_signals(close)
        new = []
        if mine:
            last = max(r["signal_date"] for r in mine)
        else:
            # A signal from just before the start doesn't count, but its 180 days do.
            before = spaced(signals[signals < STARTS])
            last = before[-1] if before else None
            if last is not None and (STARTS - last).days < WAIT:
                new.append(last)
        new += spaced(signals[signals >= STARTS], last)
        rows += [{"coin": coin, "signal_date": date, "price": float(close[date]),
                  "counts": "yes" if date >= STARTS else "no", "recorded_on": today,
                  **{f"price_{d}d": np.nan for d in LATER}} for date in new]
        for row in rows:
            for days in LATER:
                due = row["signal_date"] + pd.Timedelta(days=days)
                if row["coin"] == coin and pd.isna(row[f"price_{days}d"]) and due in close.index:
                    row[f"price_{days}d"] = float(close[due])
    return _table(rows).sort_values(["signal_date", "coin"], ignore_index=True)


def moments(dates) -> list[pd.Timestamp]:
    """When each separate moment began, whichever coins were in it."""
    return spaced(sorted(dates))


def judge(log: pd.DataFrame, closes: dict[str, pd.Series]) -> dict:
    """The one verdict, or how many moments are still needed."""
    counted = log[log["counts"] == "yes"]
    began = moments(counted["signal_date"])[:MOMENTS_NEEDED]
    ends = [c.index[-1] for c in closes.values()]
    # The slowest coin decides, unless it has stopped trading.  Its last price then stays.
    newest = min((e for e in ends if (max(ends) - e).days <= 30), default=STARTS)
    complete = sum((newest - b).days >= 2 * WAIT for b in began)
    if complete < MOMENTS_NEEDED:
        return {"done": False, "complete": complete}
    if set(counted["coin"]) - set(closes):  # A verdict without all prices could change later.
        return {"done": False, "complete": complete}
    end = began[-1] + pd.Timedelta(days=WAIT - 1)
    days = pd.date_range(STARTS, end)
    total, used = np.zeros(len(days)), 0
    for coin, dates in counted[counted["signal_date"] <= end].groupby("coin")["signal_date"]:
        value = np.log(closes[coin].reindex(pd.date_range(STARTS, end + pd.Timedelta(days=WAIT))).ffill().bfill())
        move = value.to_numpy()[WAIT:] - value.to_numpy()[:-WAIT]
        move = move[:len(days)] - move[:len(days)].mean()
        for at in days.get_indexer(dates):
            total += np.roll(move, -at)  # Entry s: this signal moved s days later.
            used += 1
    gap = total / used
    edge = len(days) // 20
    luck = float((gap[edge:-edge] >= gap[0]).mean())
    return {"done": True, "complete": complete, "gap_%": float(np.expm1(gap[0])) * 100, "luck": luck,
            "works": bool(gap[0] > 0 and luck < 0.05)}


def show(log: pd.DataFrame, closes: dict[str, pd.Series]) -> None:
    table = log.assign(signal_date=log["signal_date"].dt.date, recorded_on=log["recorded_on"].dt.date)
    for days in LATER:
        change = (log[f"price_{days}d"].astype(float) / log["price"].astype(float) - 1) * 100
        table[f"after_{days}d"] = change.map(lambda v: "waiting" if pd.isna(v) else f"{v:+.1f}%")
    table = table.drop(columns=[f"price_{d}d" for d in LATER])
    print("\n" + (table.to_string(index=False) if len(table) else "No signals yet."))
    counted = log[log["counts"] == "yes"]
    print(f"\n{len(counted)} signals count so far, in {len(moments(counted['signal_date']))} separate moments. "
          f"Signals before {STARTS.date()} are shown but don't count.")
    result = judge(log, closes)
    if result["done"]:
        print(f"VERDICT after {MOMENTS_NEEDED} moments: {'works' if result['works'] else 'not shown to work'} "
              f"(gap to usual {result['gap_%']:+.1f}%, luck does as well {result['luck']:.0%})")
    elif result["complete"] == MOMENTS_NEEDED:
        print("Ready to judge, but some prices are missing today.  Run it again later.")
    else:
        print(f"Too early to judge: {result['complete']} of {MOMENTS_NEEDED} moments are complete.")
    print("This is a record of a test, not trading advice.")


def main() -> None:
    from data_fetcher import fetch_bitcoin_data, get_ohlcv

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    log, closes, failed = read(), {}, []
    for coin in track(COINS, len(COINS), "Checking coins"):
        try:
            candles = get_ohlcv(fetch_bitcoin_data(ticker_primary=coin, ticker_fallback=coin, start="2014-01-01"))
            closes[coin] = finished(candles["Close"].astype(float), today)
        except Exception as e:  # One missing coin must not stop the others.
            failed.append(f"{coin} ({e})")
    if not closes:
        sys.exit("No prices could be downloaded, so the log was left as it is.")
    log = update(log, closes, today)
    write(log)
    show(log, closes)
    newest = {c.index[-1].date() for c in closes.values()}
    print(f"Prices up to {min(newest)}" + (f" to {max(newest)}, depending on the coin" if len(newest) > 1 else "") + ".")
    if failed:
        print("Skipped this time, and caught up on next time: " + "; ".join(failed))


if __name__ == "__main__":
    main()
