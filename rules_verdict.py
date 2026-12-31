"""
Do the well-known trading rules (trading_rules.py) work?

Two tests, both fixed before seeing any result.

Timing: each of the 13 rules trades Bitcoin and SPY (the S&P 500 with dividends)
on its own.  A rule can look good only because it was in a rising market, so its
timing is compared with the same positions slid along the price history.  A rule
"adds return" or "cuts losses" only if fewer than 5% of slides do as well, where
each slide counts the best of all 13 rules.

Ranking: the momentum, 52-week high and reversal studies rank many stocks.  Every
month this holds the best three of nine US sector funds on each, against holding
all nine.  Funds are used because lists of today's stocks leave out the failures.
It counts only if the 95% interval of the daily gap is above zero.

The slides are compared before costs, so a rule can pass and still lose money.
Costs, 0.1% per switch, are taken off the yearly returns.  Cash earns nothing, which is unkind to rules that
wait in cash.  Betting on a fall is assumed free, which is kind to that rule.

    python rules_verdict.py                  # both tests
    python rules_verdict.py ETH-USD QQQ      # only the timing test, on other assets
"""

import argparse

import numpy as np
import pandas as pd

from progress import track
from range_verdict import END, interval
from trading_rules import COST, KEYS, WIPED_OUT, compute_positions, daily_profit, year_length, yearly_figures

ASSETS = {"BTC-USD": "2014-09-17", "SPY": "1993-01-29"}
SECTORS = ["XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY"]
SECTORS_FROM = "1998-12-22"
SLIDES = 1000
PICKS = 3


def load(ticker: str, start: str) -> pd.DataFrame:
    from data_fetcher import fetch_bitcoin_data, get_ohlcv

    return get_ohlcv(fetch_bitcoin_data(ticker_primary=ticker, ticker_fallback=ticker, start=start)).loc[:END]


def _slide(position: np.ndarray, offsets: np.ndarray) -> np.ndarray:
    """*position* moved along by each offset, wrapping round.  One column each."""
    n = len(position)
    return position[(np.arange(n)[:, None] - offsets) % n]


def chance_of_luck(positions: np.ndarray, returns: np.ndarray, slides: int = SLIDES) -> pd.DataFrame:
    """How often a slid rule does as well: alone, and as the best of all the rules."""
    n, rules = positions.shape
    offsets = np.concatenate([[0], np.random.default_rng(0).integers(1, n, slides)])
    scores = {"return": np.empty((slides + 1, rules)), "fall": np.empty((slides + 1, rules))}
    for k in range(rules):
        held = np.maximum(_slide(positions[:, k], offsets) * returns[:, None], WIPED_OUT)
        scores["return"][:, k] = held.mean(axis=0)
        value = np.cumsum(np.log1p(held), axis=0)
        peak = np.maximum(np.maximum.accumulate(value, axis=0), 0)
        scores["fall"][:, k] = (value - peak).min(axis=0)
    out = {}
    for name, score in scores.items():
        z = (score - score[1:].mean(axis=0)) / np.maximum(score[1:].std(axis=0), 1e-12)
        out[f"{name}_alone"] = (z[1:] >= z[0]).mean(axis=0)
        out[f"{name}_of_all"] = (z[1:].max(axis=1)[:, None] >= z[0]).mean(axis=0)
    return pd.DataFrame(out)


def test_timing(candles: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    """One row per rule, plus holding."""
    positions = compute_positions(candles).dropna().iloc[:-1]
    close = candles["Close"].astype(float)
    returns = (close.shift(-1) / close - 1)[positions.index].to_numpy()
    year = year_length(candles.index)
    rows = {}
    for key in KEYS:
        p = positions[key].to_numpy()
        rows[key] = {**yearly_figures(daily_profit(p, returns, COST), year),
                     "in_%": (p != 0).mean() * 100, "switches_a_year": np.abs(np.diff(p)).sum() / len(p) * year}
    table = pd.DataFrame(rows).T
    luck = chance_of_luck(positions.to_numpy(), returns).set_index(pd.Index(KEYS))
    table = table.join(luck)
    table.loc["hold", ["yearly_return", "sharpe", "worst_fall", "in_%"]] = [*yearly_figures(returns, year).values(), 100]
    return table, positions.index[0]


def test_ranking(prices: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Best three sectors each month on three measures, against holding all of them."""
    close = pd.DataFrame({t: p["Close"] for t, p in prices.items()}).dropna()
    high = pd.DataFrame({t: p["High"] for t, p in prices.items()}).loc[close.index]
    measures = {
        "momentum": close.shift(21) / close.shift(252),
        "high_52w": close / high.rolling(252).max(),
        "reversal_1m": -close / close.shift(21),
    }
    returns = close.shift(-1) / close - 1
    month = close.index.to_period("M")
    first_day = month != np.roll(month, 1)
    start = np.flatnonzero(first_day & (np.arange(len(close)) >= 252))[0]
    everything = returns.mean(axis=1).to_numpy()[start:-1]
    rows = {"all nine": yearly_figures(everything, 252)}
    for name, measure in measures.items():
        best = (measure.rank(axis=1, ascending=False, method="first") <= PICKS).astype(float) / PICKS
        weights = best.where(pd.Series(first_day, index=close.index)).ffill()
        traded = weights.diff().abs().sum(axis=1)
        profit = ((weights * returns).sum(axis=1) - COST * traded).to_numpy()[start:-1]
        low, upper = interval((profit - everything)[None, :] * 100)
        rows[name] = {**yearly_figures(profit, 252), "gap_low": low, "gap_high": upper}
    return pd.DataFrame(rows).T


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("tickers", nargs="*", help="other Yahoo Finance tickers to time")
    others = parser.parse_args().tickers
    timed = {t: "1990-01-01" for t in others} or ASSETS
    jobs = [*timed.items(), *(() if others else ((s, SECTORS_FROM) for s in SECTORS))]
    prices = {ticker: load(ticker, start) for ticker, start in track(jobs, len(jobs), "Downloading")}
    results = {t: test_timing(prices[t]) for t in track(timed, len(timed), "Testing")}
    pd.set_option("display.width", 200)
    for ticker, (table, start) in results.items():
        print(f"\n=== {ticker} from {start.date()} ===")
        print(table.round(3).to_string())
        rules = table.loc[KEYS]
        for name, what in (("return", "adds return"), ("fall", "cuts losses")):
            passed = rules.index[rules[f"{name}_of_all"] < 0.05].tolist()
            print(f"VERDICT, {what}: {', '.join(passed) or 'none shown'}")
    if others:
        return
    ranking = test_ranking({s: prices[s] for s in SECTORS})
    print("\n=== Best three of nine sector funds, each month ===")
    print(ranking.round(3).to_string())
    passed = ranking.index[ranking["gap_low"] > 0].tolist()
    print(f"VERDICT, beats holding all nine: {', '.join(passed) or 'none shown'}")


if __name__ == "__main__":
    main()
