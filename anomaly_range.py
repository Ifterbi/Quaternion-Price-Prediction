"""
Does the anomaly score make the Risk page's likely range better?

The likely range (risk_plan.py) stretches a forecast of the next high and low
until the price stayed inside 80% of the time.  Here the forecast is first made
wider or narrower by how unusual today was:

    now      the range as the app has it
    score    corrected with the anomaly score of anomaly_oscillator.py
    simple   corrected with the rank of today's high-to-low range among the last
             365, to see whether an autoencoder is needed for this

The correction is a line with a bend at 0.9, fitted every day on past days only:
how far the price went, compared with the forecast, for each level of the score.
The scores come from the saved test, by networks trained only on earlier days.

Fixed before seeing any result, for the next day and the next week separately.
The score helps only if all of these hold:

    1. its range score is better than "now" on the seven coins together and on
       the six funds together, with both 95% intervals below zero
    2. it is better on at least 10 of the 13 assets
    3. the price stays inside on 75% to 85% of days on every asset

The autoencoder is worth using only if "score" also beats "simple" as in 1.
Gaps are in % of the asset's usual range score, so that wild assets don't dominate.

    python anomaly_range.py             # about a minute; needs anomaly_oscillator.py to have run
"""

import numpy as np
import pandas as pd

from anomaly_oscillator import FIRST_DAY, GROUPS, RESULTS_PATH
from price_bounds import forecast_bounds
from progress import track
from range_verdict import interval
from risk_plan import COVERAGE, LEARN_YEARS, SMALLEST, horizons, reach
from trading_rules import year_length

MIN_HISTORY = 365  # Scored days to learn from before the first correction.
BEND = 0.9
LIMIT = 5.0        # A forecast near zero can make a ratio huge.
VERSIONS = ["now", "score", "simple"]
ENOUGH_ASSETS = 10


def range_rank(candles: pd.DataFrame) -> pd.Series:
    """Share of the last 365 days with a smaller high-to-low range than today, 0 to 1."""
    return np.log(candles["High"] / candles["Low"]).rolling(365).rank(pct=True)


def correction(ratio: pd.Series, unusual: pd.Series, days: int) -> pd.Series:
    """How much wider or narrower than usual to make each day's forecast.

    *ratio* is how far the price went in the next *days* rows, compared with the
    forecast.  Row t learns only from rows whose outcome was known at t.  It is 1
    until there is enough to learn from.
    """
    s = unusual.to_numpy(dtype=float)
    x = np.column_stack([np.ones(len(s)), s, np.maximum(s - BEND, 0) / (1 - BEND)])
    y = ratio.clip(upper=LIMIT).to_numpy(dtype=float)
    usable = np.isfinite(x).all(axis=1) & np.isfinite(y)
    x0, y0 = np.where(usable[:, None], x, 0), np.where(usable, y, 0)
    xx, xy = np.cumsum(x0[:, :, None] * x0[:, None, :], axis=0), np.cumsum(x0 * y0[:, None], axis=0)
    count = np.cumsum(usable)
    out = np.ones(len(s))
    for t in range(days, len(s)):
        seen = t - days  # The last row whose outcome is known.
        if count[seen] >= MIN_HISTORY and np.isfinite(x[t]).all():
            line = np.linalg.lstsq(xx[seen], xy[seen], rcond=None)[0]
            out[t] = np.clip(x[t] @ line / (xy[seen][0] / count[seen]), 1 / LIMIT, LIMIT)
    return pd.Series(out, index=ratio.index)


def score_days(candles: pd.DataFrame, days: int, unusual: pd.Series | None) -> pd.DataFrame:
    """Whether each day's range held and its score, as in risk_plan.range_score()."""
    close = candles["Close"].astype(float)
    window = LEARN_YEARS * year_length(candles.index)
    bounds = forecast_bounds(candles, weekday=days == 1)
    widths, misses = [], []
    for moved, forecast in zip(reach(candles, days), (np.log(bounds["high"] / close), np.log(close / bounds["low"]))):
        size = forecast.clip(lower=SMALLEST)
        if unusual is not None:
            size = size * correction(moved / size, unusual, days)
        stretch = (moved / size).shift(days).rolling(window, min_periods=window // LEARN_YEARS)
        edge = size * stretch.quantile((1 + COVERAGE) / 2)
        widths.append(edge)
        misses.append((moved - edge).clip(lower=0))
    width, missed = sum(widths), sum(misses)
    score = width + 2 / (1 - COVERAGE) * missed
    return pd.DataFrame({"inside": (missed <= 1e-12).astype(float), "score": score * 100,
                         "width": width * 100}).where(score.notna())


def compare(candles: pd.DataFrame, anomaly: pd.Series, days: int) -> dict[str, pd.DataFrame]:
    """All versions on the same days: those with a corrected range."""
    unusual = {"now": None, "score": anomaly.reindex(candles.index), "simple": range_rank(candles)}
    scored = {name: score_days(candles, days, u) for name, u in unusual.items()}
    known = unusual["score"].notna()
    start = known.index[known.cumsum() >= MIN_HISTORY + days][0]
    common = pd.concat([s["score"] for s in scored.values()] + [unusual["score"]], axis=1).loc[start:].dropna().index
    return {name: s.loc[common] for name, s in scored.items()}


def judge(results: dict[str, dict[str, pd.DataFrame]], groups: dict[str, list[str]], enough: int) -> dict:
    """The pass rule for one horizon.  *results*: ticker -> version -> scored days."""
    def gap(ticker, a, b):  # In % of the asset's usual score.
        r = results[ticker]
        return (r[a]["score"] - r[b]["score"]) / r["now"]["score"].mean() * 100

    gaps = {}
    for group, tickers in groups.items():
        for a, b in (("score", "now"), ("simple", "now"), ("score", "simple")):
            daily = pd.concat([gap(t, a, b) for t in tickers], axis=1).mean(axis=1).to_numpy()
            gaps[group, f"{a} minus {b}"] = {"mean": daily.mean(), **dict(zip(("low", "high"), interval(daily[None, :])))}
    gaps = pd.DataFrame(gaps).T
    table = pd.DataFrame({t: {
        "days": len(r["now"]),
        **{f"inside_{v}": r[v]["inside"].mean() * 100 for v in VERSIONS},
        **{f"score_{v}": r[v]["score"].mean() for v in VERSIONS},
        "score_gap_%": gap(t, "score", "now").mean(), "simple_gap_%": gap(t, "simple", "now").mean(),
    } for t, r in results.items()}).T

    def better(pair):
        return all(gaps.loc[(g, pair), "high"] < 0 for g in groups)

    def helps(version):
        return bool(better(f"{version} minus now") and (table[f"{version}_gap_%"] < 0).sum() >= enough
                    and table[f"inside_{version}"].between(75, 85).all())

    return {"gaps": gaps, "table": table, "score_helps": helps("score"), "simple_helps": helps("simple"),
            "autoencoder_needed": better("score minus simple")}


def main() -> None:
    from rules_verdict import load

    saved = pd.read_csv(RESULTS_PATH, parse_dates=["date"], usecols=["ticker", "date", "anomaly"])
    tickers = sum(GROUPS.values(), [])
    prices = {t: load(t, FIRST_DAY) for t in track(tickers, len(tickers), "Downloading")}
    results = {"day": {}, "week": {}}
    for ticker in track(tickers, len(tickers), "Testing"):
        anomaly = saved[saved["ticker"] == ticker].set_index("date")["anomaly"]
        for name, days in horizons(prices[ticker].index).items():
            results[name][ticker] = compare(prices[ticker], anomaly, days)
    pd.set_option("display.width", 220)
    for name, by_ticker in results.items():
        s = judge(by_ticker, GROUPS, ENOUGH_ASSETS)
        print(f"\n=== Next {name}: range score (lower is better) and share of days inside ===")
        print(s["table"].round(2).to_string())
        print("\ngap in % of the usual score, with 95% interval (below zero is better):")
        print(s["gaps"].round(2).to_string())
        print(f"VERDICT, next {name}: the anomaly score", "helps" if s["score_helps"] else "is not shown to help")
        print(f"VERDICT, next {name}: today's plain range", "helps" if s["simple_helps"] else "is not shown to help")
        print(f"VERDICT, next {name}: the autoencoder is", "better" if s["autoencoder_needed"] else "not shown to be better",
              "than the plain range")


if __name__ == "__main__":
    main()
