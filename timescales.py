"""
Does the momentum-and-anomaly signal work better on another time scale?

It is the signal of momentum_sizing.py, with everything the same except:

    look-back  short   1, 2 and 4 weeks
               medium  1, 2 and 3 months
               mixed   1, 3 and 12 months, as in the app and in the log
               long    6, 9 and 12 months
    holding    how long a trade stays open after its last signal, and how far
               ahead the expected move looks: 1, 5 or 20 trading days
    candles    daily, or weekly: then it decides once a week, on weekly closes and
               the week's average anomaly score, and holds for 1 or 4 weeks

That makes 20 versions.  A buy holds the asset and a sell goes to cash.  All are
compared on the same days, assets in equal parts, after 0.1% per switch.

Fixed before seeing any result.  With 20 versions one will look best by luck, so:

- another scale is better only if its daily gain over the app's version (mixed, 5
  days, daily) is larger than the best of all 19 would reach by chance 5% of the
  time, on resampled blocks of 60 days
- its timing is real only if fewer than 5% of slides do as well, where each slide
  counts the best of all 20.  Slides of less than 5% of the days are left out
- "agreement" shows whether versions that did well in the first half of the years
  also did in the second: 1 is the same order, 0 is no relation

This does not touch the rule in momentum_log.py, which stays fixed.

    python timescales.py   # under a minute; needs anomaly_oscillator.py to have run
"""

import numpy as np
import pandas as pd

import anomaly_oscillator as ao
from anomaly_range import correction
from progress import track
from trading_rules import COST, daily_profit, year_length, yearly_figures

LOOK_BACKS = {"short": [0.25, 0.5, 1], "medium": [1, 2, 3], "mixed": [1, 3, 12], "long": [6, 9, 12]}  # In months.
DAYS_HELD, WEEKS_HELD = [1, 5, 20], [1, 4]
APP = "mixed, 5 days, daily"
WEEKS_USUAL = 26
BLOCK = 60


def direction(close: pd.Series, spread: pd.Series, months: list, year: int) -> pd.Series:
    """-1 (falling) to 1 (rising).  *year* is the number of candles in one."""
    log = np.log(close)
    parts = []
    for m in months:
        n = max(1, round(year * m / 12))
        parts.append(np.tanh(log.diff(n) / (spread * n ** 0.5)))
    return sum(parts) / len(parts)


def hold(signal: pd.Series, candles: int) -> pd.Series:
    """1 after a buy and -1 after a sell, until the opposite or *candles* without a signal."""
    fired = pd.Series(np.where(signal > ao.BUY, 1.0, np.where(signal < -ao.BUY, -1.0, np.nan)), index=signal.index)
    return (fired.ffill(limit=candles - 1) if candles > 1 else fired).fillna(0.0)


def positions_for(close: pd.Series, spread: pd.Series, unusual: pd.Series, held: list, year: int) -> dict:
    """Positions of every look-back and holding time on one kind of candle."""
    log, out = np.log(close), {}
    for n in held:
        ratio = (log.shift(-n) - log).abs() / (spread * n ** 0.5)
        size = correction(ratio, unusual, n)
        for name, months in LOOK_BACKS.items():
            out[name, n] = hold((direction(close, spread, months, year) * size / 2).clip(-1, 1), n)
    return out


def weekly(candles: pd.DataFrame, unusual: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Closes and average anomaly scores of finished weeks, dated on their last trading day."""
    coins = year_length(candles.index) == 365
    ends = candles.index.to_period("W-SUN" if coins else "W-FRI")
    by_week = pd.DataFrame({"close": candles["Close"].astype(float), "unusual": unusual.reindex(candles.index),
                            "day": candles.index}).groupby(ends)
    weeks = pd.DataFrame({"close": by_week["close"].last(), "unusual": by_week["unusual"].mean(), "day": by_week["day"].last()})
    if weeks["day"].iloc[-1] < weeks.index[-1].end_time.normalize():
        weeks = weeks.iloc[:-1]  # This week isn't over, so its close can still change.
    weeks = weeks.set_index("day")
    return weeks["close"], weeks["unusual"]


def all_versions(candles: pd.DataFrame, unusual: pd.Series) -> pd.DataFrame:
    """One column of daily positions per version, each known at that day's close."""
    close, unusual = candles["Close"].astype(float), unusual.reindex(candles.index)
    out = {f"{name}, {n} day{'s' * (n > 1)}, daily": p for (name, n), p in positions_for(
        close, ao.usual_spread(candles), unusual, DAYS_HELD, year_length(candles.index)).items()}
    week_close, week_unusual = weekly(candles, unusual)
    spread = np.log(week_close).diff().rolling(WEEKS_USUAL).std().shift(1).replace(0, np.nan)
    for (name, n), p in positions_for(week_close, spread, week_unusual, WEEKS_HELD, 52).items():
        out[f"{name}, {n} week{'s' * (n > 1)}, weekly"] = p.reindex(candles.index).ffill().fillna(0.0)
    return pd.DataFrame(out)


def chance_of_luck(held: dict, move: np.ndarray) -> pd.DataFrame:
    """Share of slides that do as well, alone and as the best of all versions.  Assets slide together."""
    n = len(move)
    spectrum, edge, scores = np.fft.rfft(np.nan_to_num(move), axis=0), n // 20, {}
    for name, p in held.items():
        slid = np.fft.irfft((np.conj(np.fft.rfft(p, axis=0)) * spectrum).sum(axis=1), n=n)
        far = slid[edge:n - edge]
        scores[name] = np.r_[slid[0], far] - far.mean()
        scores[name] /= max(far.std(), 1e-12)
    z = pd.DataFrame(scores)
    return pd.DataFrame({"luck_alone": (z[1:] >= z.iloc[0]).mean(),
                         "luck_of_all": {v: (z[1:].max(axis=1) >= z[v][0]).mean() for v in z}})


def chance_of_best(gains: pd.DataFrame, draws: int = 2000) -> pd.Series:
    """How often the best of versions without any real gain would look as good as each one."""
    x, rng = gains.to_numpy(), np.random.default_rng(0)
    n = len(x)
    total = np.vstack([np.zeros(x.shape[1]), np.cumsum(np.vstack([x, x[:BLOCK]]), axis=0)])
    starts = rng.integers(0, n, (draws, int(np.ceil(n / BLOCK))))
    means = (total[starts + BLOCK] - total[starts]).sum(axis=1) / (starts.shape[1] * BLOCK)
    spread = np.maximum(means.std(axis=0), 1e-12)
    best = ((means - x.mean(axis=0)) / spread).max(axis=1)
    return pd.Series([(best >= v).mean() for v in x.mean(axis=0) / spread], index=gains.columns)


def compare(positions: dict[str, pd.DataFrame], moves: dict[str, pd.Series]) -> dict:
    """Results of every version for some assets in equal parts.  *moves* are next-day returns."""
    move = pd.DataFrame(moves).sort_index()
    names = list(next(iter(positions.values())))
    year, x = year_length(move.index), move.to_numpy()
    held = {v: np.maximum(pd.DataFrame({t: p[v] for t, p in positions.items()}).reindex(move.index)[list(moves)]
                          .fillna(0).to_numpy(), 0) for v in names}
    profit = pd.DataFrame({v: np.nanmean(np.column_stack([
        np.where(np.isnan(m), np.nan, daily_profit(p, np.nan_to_num(m), COST)) for p, m in zip(held[v].T, x.T)
    ]), axis=1) for v in names}, index=move.index)
    holding = np.nanmean(x, axis=1)
    growth = np.log1p(profit)
    table = pd.DataFrame({v: {
        **yearly_figures(profit[v].to_numpy(), year), "in_market_%": held[v].mean() * 100,
        "switches_a_year": np.abs(np.diff(held[v], axis=0)).sum() / x.shape[1] / len(x) * year,
    } for v in names}).T
    table = table.join(chance_of_luck(held, x))
    gains = growth.drop(columns=APP).sub(growth[APP], axis=0)
    table["gain_by_luck"] = chance_of_best(gains)
    half = len(profit) // 2
    sharpe = lambda part: part.mean() / part.std().replace(0, np.nan)
    first, second = sharpe(profit.iloc[:half]) * year ** 0.5, sharpe(profit.iloc[half:]) * year ** 0.5
    table["sharpe_1st_half"], table["sharpe_2nd_half"] = first, second
    table.loc["hold"] = {**yearly_figures(holding, year), "in_market_%": 100.0}
    return {"table": table, "agreement": first.corr(second, method="spearman"), "middle": move.index[half],
            "better": table.index[table["gain_by_luck"] < 0.05].tolist(),
            "real": table.index[table["luck_of_all"] < 0.05].tolist()}


def main() -> None:
    from rules_verdict import load

    saved = pd.read_csv(ao.RESULTS_PATH, parse_dates=["date"], usecols=["ticker", "date", "anomaly", "next_return"])
    positions, moves = {}, {}
    tickers = sum(ao.GROUPS.values(), [])
    for ticker in track(tickers, len(tickers), "Testing"):
        rows = saved[saved["ticker"] == ticker].set_index("date")
        candles = load(ticker, ao.FIRST_DAY)
        # The slowest version needs a year.
        rows = rows[rows.index >= candles.index[min(year_length(candles.index) + ao.USUAL, len(candles) - 1)]]
        positions[ticker] = all_versions(candles, saved[saved["ticker"] == ticker].set_index("date")["anomaly"])
        moves[ticker] = rows["next_return"]
    pd.set_option("display.width", 250)
    for group, chosen in ao.GROUPS.items():
        s = compare({t: positions[t] for t in chosen}, {t: moves[t] for t in chosen})
        print(f"\n=== {len(chosen)} {group}, buy then go to cash, after costs ===")
        print(s["table"].round(3).to_string())
        print(f"agreement between the halves (split at {s['middle'].date()}): {s['agreement']:+.2f}")
        print("VERDICT, better than the app's time scale:", "; ".join(s["better"]) or "none shown")
        print("VERDICT, timing better than luck:", "; ".join(s["real"]) or "none shown")


if __name__ == "__main__":
    main()
