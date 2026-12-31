"""
A log of the "momentum and anomalies" signals on coins, and of what they earned.

momentum_sizing.py looked promising on seven coins from 2019 to 2026, but those
prices have been used for many tests.  So the rule was fixed on 31 December 2026,
and only decisions from that day's close on count.  This is a record of a test.
It is not trading advice.

The rule, for seven coins, at every daily close (midnight UTC):

- Direction: how far the price rose or fell over the last 1, 3 and 12 months,
  compared with its usual moves, averaged.  -1 to 1.
- Size: how large the next five days' move should be after a day this unusual,
  learned from past days.  Four frozen autoencoders say how unusual a day was.
- Signal: direction * size / 2.  Above 0.3 is a buy and below -0.3 a sell.
- A position is held until the opposite signal, or for five days after the last one.

It is judged once, on the decisions of five years, up to 30 December 2031.  A buy
holds the coin, a sell goes to cash, and the seven coins count equally.  The rule
works if both hold:

- after a cost of 0.1% per switch, it earned more than always holding each coin in
  the same average amount
- fewer than 5% of slides of its positions along the prices do as well.  Slides of
  less than 5% of the days are left out, as they are nearly the same trades

If the edge of 2019 to 2026 is real, this finds it about 73% of the time.  A rule
that knows nothing passes about 7% of the time.

Do not change the rule: that would restart the test.  It stands on its own here,
and its networks and old scores are in momentum_log_rule.npz, so that changes and
new training elsewhere in the project cannot alter it.

    python momentum_log.py     # Any time.  It catches up on whatever it missed.
"""

import hashlib
import io
import os
import sys

import numpy as np
import pandas as pd

from progress import track

STARTS = pd.Timestamp("2026-12-31")
ENDS = pd.Timestamp("2031-12-31")  # The last decision is made the day before.
COINS = ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD"]
LEVEL, HOLD, COST = 0.3, 5, 0.001
MONTHS, YEAR, USUAL = [1, 3, 12], 365, 60
MIN_HISTORY, BEND, LIMIT, SCALE_LIMIT = 365, 0.9, 5.0, 10.0
SEEDS, LAYERS = [1, 2, 3, 4], 6
TOO_NEAR = 20  # Slides of less than 1/20 of the days are left out.

FOLDER = os.path.dirname(os.path.abspath(__file__))
PATH = os.path.join(FOLDER, "momentum_log.csv")
FROZEN = os.path.join(FOLDER, "momentum_log_rule.npz")
FINGERPRINT = "66409f0788b4bf4676b209051829f80a45bedebe50fc669bf53ec73e0c1e2e89"
COLUMNS = ["date", "coin", "close", "direction", "unusual", "size", "expected_move_%", "signal", "position", "counts",
           "recorded_on"]


# ── The rule ──────────────────────────────────


def load_frozen(path: str = FROZEN) -> dict:
    with open(path, "rb") as f:
        content = f.read()
    if hashlib.sha256(content).hexdigest() != FINGERPRINT:
        raise ValueError(f"{path} was changed. The log only makes sense with the original file.")
    with np.load(io.BytesIO(content)) as f:
        return dict(f)


def usual_spread(close: pd.Series) -> pd.Series:
    return np.log(close).diff().rolling(USUAL).std().shift(1).replace(0, np.nan)


def day_values(candles: pd.DataFrame) -> pd.DataFrame:
    """The 14 values the autoencoders read, in their order."""
    open_, high, low, close, volume = (candles[c].astype(float) for c in ("Open", "High", "Low", "Close", "Volume"))
    log, change, spread = np.log(close), np.log(close).diff(), usual_spread(close)
    top, bottom = np.maximum(open_, close), np.minimum(open_, close)
    size, volume = np.log(high / low), volume.where(volume > 0)
    size = size.where(size > 0, 1e-9)
    smooth = lambda v: v.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    move = close.diff()
    gain, loss = smooth(move.clip(lower=0)), smooth(-move.clip(upper=0))
    return pd.DataFrame({
        "move": change / spread,
        "gap": np.log(open_ / close.shift(1)) / spread,
        "body": np.log(close / open_) / spread,
        "upper_wick": np.log(high / top) / spread,
        "lower_wick": np.log(bottom / low) / spread,
        "range": np.log(size / size.rolling(USUAL).mean().shift(1)),
        "volume": np.log(volume / volume.rolling(USUAL, min_periods=USUAL // 2).mean().shift(1)),
        "jumpiness": np.log(change.rolling(5).std() / spread),
        "week": log.diff(5) / (spread * 5 ** 0.5),
        "month": log.diff(21) / (spread * 21 ** 0.5),
        "rsi": gain / (gain + loss),
        "bollinger": (close - close.rolling(20).mean()) / (2 * close.rolling(20).std()),
        "below_high": np.log(close / high.rolling(USUAL).max()) / (spread * USUAL ** 0.5),
        "trend": np.log(close / close.rolling(50).mean()) / (spread * 50 ** 0.5),
    }).replace([np.inf, -np.inf], np.nan)


def redraw(frozen: dict, seed: int, x: np.ndarray) -> np.ndarray:
    """What one autoencoder makes of some days."""
    part = lambda name: frozen[f"{seed}_{name}"].astype(float)
    for n in range(LAYERS):
        x = x @ part(f"dense{n}_w") + part(f"dense{n}_b")
        if n < LAYERS - 1:
            x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))
        if f"{seed}_norm{n}_mean" in frozen:
            x = (x - part(f"norm{n}_mean")) / np.sqrt(part(f"norm{n}_var") + 1e-3) * part(f"norm{n}_gamma") + part(f"norm{n}_beta")
    return x


def how_unusual(candles: pd.DataFrame, coin: str, frozen: dict) -> pd.Series:
    """0 to 1.  Old days have their saved scores; later ones are scored by the frozen networks."""
    old = pd.Series(frozen["scores"][:, list(frozen["coins"]).index(coin)], index=pd.to_datetime(frozen["days"]))
    new = candles.index[candles.index > old.index[-1]]
    if not len(new):
        return old
    raw, scores = day_values(candles).loc[new].to_numpy(dtype=float), []
    for seed in SEEDS:
        median, mean, std, errors = (frozen[f"{seed}_{k}"] for k in ("median", "mean", "std", "errors"))
        x = np.clip((np.where(np.isfinite(raw), raw, median) - mean) / (std + 1e-8), -SCALE_LIMIT, SCALE_LIMIT)
        error = np.abs(redraw(frozen, seed, x) - x).mean(axis=1)
        scores.append(np.interp(error, errors, np.linspace(0, 1, len(errors))))
    return pd.concat([old, pd.Series(np.mean(scores, axis=0), index=new)])


def size_of_move(ratio: pd.Series, unusual: pd.Series) -> pd.Series:
    """How large a move to expect, compared with usual: a bent line fitted on past days."""
    s = unusual.to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(s)), s, np.maximum(s - BEND, 0) / (1 - BEND)])
    y = ratio.clip(upper=LIMIT).to_numpy(dtype=float)
    usable = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x0, y0 = np.where(usable[:, None], x, 0), np.where(usable, y, 0)
    xx, xy = np.cumsum(x0[:, :, None] * x0[:, None, :], axis=0), np.cumsum(x0 * y0[:, None], axis=0)
    count, out = np.cumsum(usable), np.ones(len(s))
    for t in range(HOLD, len(s)):
        seen = t - HOLD  # The last day whose outcome is known.
        if count[seen] >= MIN_HISTORY and np.isfinite(x[t]).all():
            line = np.linalg.lstsq(xx[seen], xy[seen], rcond=None)[0]
            out[t] = np.clip(x[t] @ line / (xy[seen][0] / count[seen]), 1 / LIMIT, LIMIT)
    return pd.Series(out, index=ratio.index)


def find_signals(candles: pd.DataFrame, coin: str, frozen: dict) -> pd.DataFrame:
    """The signal of every day, and what it is made of."""
    close = candles["Close"].astype(float)
    log, spread = np.log(close), usual_spread(close)
    direction = 0
    for months in MONTHS:
        days = round(YEAR * months / 12)
        direction = direction + np.tanh(log.diff(days) / (spread * days ** 0.5)) / len(MONTHS)
    unusual = how_unusual(candles, coin, frozen).reindex(candles.index)
    usual = spread * HOLD ** 0.5
    ratio = (log.shift(-HOLD) - log).abs() / usual
    size = size_of_move(ratio, unusual)
    return pd.DataFrame({
        "close": close, "direction": direction, "unusual": unusual, "size": size,
        "expected_move_%": usual * ratio.shift(HOLD).expanding(USUAL).mean() * size * 100,
        "signal": (direction * size / 2).clip(-1, 1),
    })


def hold(signal) -> np.ndarray:
    """1 after a buy and -1 after a sell, until the opposite or five days without a signal."""
    signal = np.asarray(signal, dtype=float)
    fired = np.where(signal > LEVEL, 1.0, np.where(signal < -LEVEL, -1.0, np.nan))
    return pd.Series(fired).ffill(limit=HOLD - 1).fillna(0.0).to_numpy()


# ── The log ───────────────────────────────────


def _table(rows) -> pd.DataFrame:
    """A log with real dates, also when it is empty."""
    log = pd.DataFrame(rows, columns=COLUMNS)
    return log.assign(**{c: pd.to_datetime(log[c]) for c in ("date", "recorded_on")})


def read(path: str = PATH) -> pd.DataFrame:
    if not os.path.exists(path):
        return _table([])
    log = pd.read_csv(path, float_precision="round_trip")  # The default can alter the last digit.
    if list(log) != COLUMNS:
        raise ValueError(f"{path} does not look like the momentum log, so it was left alone.")
    return _table(log)


def write(log: pd.DataFrame, path: str = PATH) -> None:
    """Replace the file in one step, so a crash can't leave half of it."""
    log.to_csv(path + ".new", index=False, date_format="%Y-%m-%d")
    os.replace(path + ".new", path)


def update(log: pd.DataFrame, candles: dict[str, pd.DataFrame], today: pd.Timestamp, frozen: dict) -> pd.DataFrame:
    """Add every finished day that isn't logged yet.  What is already logged never changes."""
    parts = [log]
    for coin, prices in candles.items():
        mine = log[log["coin"] == coin].sort_values("date")
        # The four days before the start can still hold a position open.
        after = mine["date"].iloc[-1] if len(mine) else STARTS - pd.Timedelta(days=HOLD)
        if prices.index[-1] <= after:
            continue
        found = find_signals(prices, coin, frozen)
        new = found[found.index > after].rename_axis("date").reset_index()
        # Positions follow from the signals as they were logged.
        position = hold(np.concatenate([mine["signal"].to_numpy(dtype=float), new["signal"]]))[len(mine):]
        parts.append(_table(new.assign(coin=coin, position=position.astype(int), recorded_on=today,
                                       counts=np.where(new["date"] >= STARTS, "yes", "no"))))
    parts = [p for p in parts if len(p)]
    if not parts:
        return log
    return pd.concat(parts).sort_values(["date", "coin"], ignore_index=True)


def trades(log: pd.DataFrame) -> pd.DataFrame:
    """Every buy and sell in the log, with its result so far, before costs."""
    rows = []
    for coin, mine in log.sort_values("date").groupby("coin"):
        mine = mine.reset_index(drop=True)
        for _, held in mine.groupby((mine["position"] != mine["position"].shift()).cumsum()):
            side = held["position"].iloc[0]
            if side == 0:
                continue
            after = held.index[-1] + 1
            closed = after < len(mine)
            end = mine.loc[after if closed else held.index[-1]]
            rows.append({
                "coin": coin, "signal": "buy" if side > 0 else "sell", "date": held["date"].iloc[0].date(),
                "price": held["close"].iloc[0], "closed": end["date"].date() if closed else "open",
                "price_since_%": (end["close"] / held["close"].iloc[0] - 1) * 100,
                "right": bool((end["close"] - held["close"].iloc[0]) * side > 0),
                "counts": held["counts"].iloc[0],
            })
    columns = ["coin", "signal", "date", "price", "closed", "price_since_%", "right", "counts"]
    return pd.DataFrame(rows, columns=columns).sort_values(["date", "coin"], ignore_index=True)


def results(log: pd.DataFrame) -> dict | None:
    """What the counted decisions earned, coins in equal parts, up to the end of the test."""
    counted = log[(log["counts"] == "yes") & (log["date"] <= ENDS)]
    if counted["date"].nunique() < 2:
        return None
    days = pd.date_range(STARTS, counted["date"].max())
    grid = lambda column: counted.pivot(index="date", columns="coin", values=column).reindex(days).ffill()
    close = grid("close")
    # Each decision earns the next day's move.  The last day has none yet.
    move = (close.shift(-1) / close - 1).fillna(0).to_numpy()[:-1]
    held = np.maximum(grid("position").fillna(0).to_numpy()[:-1], 0)  # A sell goes to cash.
    cost = COST * np.abs(np.diff(held, axis=0, prepend=0))
    profit, holding = (held * move - cost).mean(axis=1), move.mean(axis=1)

    def figures(daily):
        value = np.cumprod(1 + daily)
        return {"return_%": (value[-1] - 1) * 100,
                "worst_fall_%": (value / np.maximum(np.maximum.accumulate(value), 1) - 1).min() * 100}

    return {"days": len(move), "held": held, "move": move, "rule": figures(profit), "holding": figures(holding),
            "in_market_%": held.mean() * 100,
            "extra_%": float((held * (move - move.mean(axis=0)) - cost).mean() * YEAR * 100)}


def judge(log: pd.DataFrame, missing=()) -> dict:
    """The one verdict.  *missing* are coins without prices this time."""
    newest = log.groupby("coin")["date"].max()
    # The slowest coin decides, unless it has stopped trading.  Its last price then stays.
    trading = newest[(newest.max() - newest).dt.days <= 30] if len(newest) else newest
    if len(newest) < len(COINS) or missing or trading.min() < ENDS:
        return {"done": False}
    r = results(log)
    n = len(r["held"])
    # Entry s: the sum if all positions had come s days later.
    slid = np.fft.irfft((np.conj(np.fft.rfft(r["held"], axis=0)) * np.fft.rfft(r["move"], axis=0)).sum(axis=1), n=n)
    edge = n // TOO_NEAR
    luck = float((slid[edge:n - edge] >= slid[0] - 1e-12).mean())
    return {"done": True, "extra_%": r["extra_%"], "luck": luck, "works": bool(r["extra_%"] > 0 and luck < 0.05)}


def show(log: pd.DataFrame, missing=()) -> None:
    pd.set_option("display.width", 200)
    if not len(log):
        print("\nNothing logged yet.")
        return
    latest = log.sort_values("date").groupby("coin").tail(1).set_index("coin").reindex([c for c in COINS if c in set(log["coin"])])
    now = latest["position"].map({1: "bought", -1: "sold", 0: "none"})
    print("\nNewest signals (above 0.3 is a buy, below -0.3 a sell):")
    print(pd.DataFrame({"day": latest["date"].dt.date, "price": latest["close"].map(lambda p: f"{p:,.4g}" if p < 1 else f"{p:,.2f}"),
                        "signal": latest["signal"].map("{:+.2f}".format), "position": now,
                        "expected 5-day move": latest["expected_move_%"].map("±{:.1f}%".format)}).to_string())
    made = trades(log)
    if len(made):
        shown = made.tail(20).assign(**{"price_since_%": made["price_since_%"].map("{:+.1f}".format)})
        print(f"\nTrades{' (the newest 20)' if len(made) > 20 else ''}:\n{shown.to_string(index=False)}")
    print(f"Only decisions from {STARTS.date()} on count.  Trades marked \"no\" were already open.")
    r, verdict = results(log), judge(log, missing)
    if r:
        print(f"\nCounted so far: {r['days']} days.  Buy, then go to cash: {r['rule']['return_%']:+.1f}% after costs "
              f"(worst fall {r['rule']['worst_fall_%']:.0f}%).  Just holding: {r['holding']['return_%']:+.1f}% "
              f"(worst fall {r['holding']['worst_fall_%']:.0f}%).")
    if verdict["done"]:
        print(f"VERDICT: {'works' if verdict['works'] else 'not shown to work'} "
              f"(timing earned {verdict['extra_%']:+.1f}% a year after costs, luck does as well {verdict['luck']:.0%})")
    elif log["date"].max() >= ENDS:
        print("Ready to judge, but some prices are missing today.  Run it again later.")
    else:
        print(f"Too early to judge: the one verdict comes after {ENDS.date()}.")
    print("This is a record of a test, not trading advice.")


def main() -> None:
    from data_fetcher import fetch_bitcoin_data, get_ohlcv
    from panic_log import finished

    today = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    frozen, log, candles, failed = load_frozen(), read(), {}, []
    for coin in track(COINS, len(COINS), "Checking coins"):
        try:
            prices = get_ohlcv(fetch_bitcoin_data(ticker_primary=coin, ticker_fallback=coin, start="2014-01-01"))
            candles[coin] = prices.loc[:finished(prices["Close"], today).index[-1]]
        except Exception as e:  # One missing coin must not stop the others.
            failed.append(f"{coin} ({e})")
    if not candles:
        sys.exit("No prices could be downloaded, so the log was left as it is.")
    log = update(log, candles, today, frozen)
    write(log)
    show(log, failed)
    if failed:
        print("Skipped this time, and caught up on next time: " + "; ".join(failed))


if __name__ == "__main__":
    main()
