"""
Can better thresholds be found for the trading rules and the oscillator?

Picking whatever worked best on all the data always looks good and proves
nothing.  So at the start of every year each rule picks its thresholds from the
days before, by return per unit of risk (Sharpe ratio) after costs, and trades
the coming year with them.  This starts after three years of history, on 13 assets.

"Tuned" is then compared with the usual settings on the same days.  Fixed before
seeing any result: new thresholds are worth using only if the daily gap, averaged
over the assets after dividing each by its usual daily move, has a 95% interval
above zero, and the gap is positive for coins and for funds taken separately.
With 14 comparisons, about one in three such tests would pass one by luck.

"Hindsight" picks the best thresholds on all the days it trades.  Nobody could
have done that; it shows how good tuning looks when it cheats.

    python tune_rules.py
"""

from itertools import product

import numpy as np
import pandas as pd

import rules_oscillator as ro
from progress import track
from range_verdict import interval
from risk_verdict import OTHERS
from rules_verdict import ASSETS, load
from trading_rules import KEYS, SETTINGS, _measure, daily_profit, rule_position, year_length

FIRST_YEARS = 3
GRIDS = {
    "momentum": {"rise": [-0.1, -0.05, 0.0, 0.05, 0.1, 0.2]},
    "high_52w": {"near": [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]},
    "trend_10m": {"margin": [0.0, 0.01, 0.02, 0.03, 0.05]},
    "trend_12m": {"rise": [0.0, 0.05, 0.1, 0.2]},
    "reversal_1w": {"drop": [0.0, 0.01, 0.02, 0.05, 0.1]},
    "reversal_1m": {"drop": [0.0, 0.02, 0.05, 0.1, 0.2]},
    "ma_50": {"margin": [0.0, 0.01, 0.02, 0.03, 0.05]},
    "ma_150": {"margin": [0.0, 0.01, 0.02, 0.03, 0.05]},
    "ma_200": {"margin": [0.0, 0.01, 0.02, 0.03, 0.05]},
    "rsi": {"buy": [20, 25, 30, 35, 40, 45], "sell": [55, 60, 65, 70, 75, 80]},
    "macd": {"margin": [0.0, 0.05, 0.1, 0.2, 0.3]},
    "bollinger": {"buy": [-2.5, -2.0, -1.5, -1.0], "sell": [0.0, 1.0, 1.5, 2.0, 2.5]},
    "fibonacci": {"level": [0.236, 0.382, 0.5, 0.618, 0.786]},
    "oscillator": {"level": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]},
}
USUAL = {**SETTINGS, "oscillator": {"level": ro.BUY}}


def choices(key: str) -> list[dict]:
    """Every combination in the grid, with the usual settings first, so they win ties."""
    grid = GRIDS[key]
    every = [dict(zip(grid, values)) for values in product(*grid.values())]
    return [USUAL[key]] + [c for c in every if c != USUAL[key]]


def tune(positions: np.ndarray, returns: np.ndarray, years: np.ndarray) -> dict:
    """Pick a column of *positions* each year from the days before it, and trade it.

    The first ``FIRST_YEARS`` calendar years in *years* are only learned from.
    Column 0 holds the usual settings.
    """
    profits = np.column_stack([daily_profit(p, returns) for p in positions.T])
    before = lambda rows: _sharpe(profits[:rows])
    picks, held = {}, positions[:, 0].copy()
    trading = np.unique(years)[FIRST_YEARS:]
    for year in trading:
        rows = np.flatnonzero(years == year)
        # The last known return is that of the day before yesterday's close.
        picks[int(year)] = int(np.argmax(before(rows[0] - 1)))
        held[rows] = positions[rows, picks[int(year)]]
    live = years >= trading[0]
    best = int(np.argmax(_sharpe(profits[live])))
    return {"live": live, "picks": picks, "best": best,
            "tuned": daily_profit(held, returns)[live], "usual": profits[live, 0], "hindsight": profits[live, best]}


def _sharpe(profits: np.ndarray) -> np.ndarray:
    spread = profits.std(axis=0)
    return np.where(spread > 1e-12, profits.mean(axis=0) / np.maximum(spread, 1e-12), 0.0)


def tune_asset(candles: pd.DataFrame, keys=KEYS, oscillator: pd.Series | None = None) -> dict:
    """Results of tune() for every rule on one asset, with dates."""
    close = candles["Close"].astype(float)
    returns = close.shift(-1) / close - 1
    out, m = {}, _measure(candles)
    for key in keys:
        if key == "oscillator":
            table = pd.DataFrame({i: ro.trade(oscillator.to_numpy(), c["level"]) for i, c in enumerate(choices(key))},
                                 index=oscillator.index)
        else:
            table = pd.DataFrame({i: rule_position(key, m, **c) for i, c in enumerate(choices(key))})
        table = table.dropna().loc[lambda t: returns[t.index].notna()]
        result = tune(table.to_numpy(), returns[table.index].to_numpy(), table.index.year.to_numpy())
        out[key] = {**result, "dates": table.index[result["live"]], "year": year_length(candles.index)}
    return out


def compare(results: dict[str, dict], key: str) -> dict:
    """One rule over all assets: average Sharpe ratios and the pooled daily gap."""
    gaps, rows = {}, []
    for ticker, by_rule in results.items():
        if key not in by_rule:
            continue
        r = by_rule[key]
        scale = r["year"] ** 0.5
        rows.append({name: float(_sharpe(r[name][:, None])[0]) * scale for name in ("usual", "tuned", "hindsight")})
        gaps[ticker] = pd.Series((r["tuned"] - r["usual"]) / r["move"], index=r["dates"])
    table = pd.DataFrame(gaps).sort_index()
    kinds = {kind: table[[t for t in table if t.endswith("-USD") == (kind == "coins")]] for kind in ("coins", "funds")}
    pooled = table.mean(axis=1).to_numpy() * 100
    low, high = interval(pooled[None, :])
    scores = pd.DataFrame(rows)
    parts = {kind: float(t.mean(axis=1).mean()) * 100 for kind, t in kinds.items()}
    return {
        **scores.mean().to_dict(), "tuned_better_on": f"{(scores['tuned'] > scores['usual'] + 1e-9).sum()} of {len(scores)}",
        "gap": float(pooled.mean()), "low": low, "high": high, **parts,
        "passes": bool(low > 0 and all(v > 0 for v in parts.values())),
    }


def main() -> None:
    starts = {**ASSETS, **{t: "1990-01-01" for t in OTHERS}}
    results = {}
    for ticker, start in track(starts.items(), len(starts), "Tuning"):
        candles = load(ticker, start)
        results[ticker] = tune_asset(candles)
        if ticker in ro.PERIODS:
            oscillator = ro.live_oscillator(candles, ticker)
            results[ticker] |= tune_asset(candles, ["oscillator"], oscillator)
        for r in results[ticker].values():
            r["move"] = candles["Close"].pct_change()[r["dates"]].std()
    pd.set_option("display.width", 220)
    table = pd.DataFrame({key: compare(results, key) for key in GRIDS}).T
    print("\n=== Return per unit of risk (Sharpe ratio), and tuned minus usual in % of a usual daily move ===")
    print(table.to_string(float_format=lambda v: f"{v:.3f}"))
    print("\n=== Thresholds picked for the newest year, and how often the pick changed ===")
    for key in GRIDS:
        options = choices(key)
        newest = {t: options[list(r[key]["picks"].values())[-1]] for t, r in results.items() if key in r}
        changes = [np.mean(np.diff(list(r[key]["picks"].values())) != 0) for r in results.values() if key in r]
        show = {t: "/".join(f"{v:g}" for v in c.values()) for t, c in newest.items()}
        print(f"{key} (usual {'/'.join(f'{v:g}' for v in USUAL[key].values())}): {show}, changed {np.mean(changes):.0%} of years")
    passed = table.index[table["passes"].astype(bool)].tolist()
    print("\nVERDICT, worth tuning:", ", ".join(passed) or "none shown")


if __name__ == "__main__":
    main()
