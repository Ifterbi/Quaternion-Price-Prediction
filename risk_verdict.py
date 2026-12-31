"""
Do the likely range and the risk rule of risk_plan.py work?

Fixed before seeing any result:

Range: works if, on Bitcoin and on SPY, the price stays inside it on 75% to 85% of
days, and its score is better than the same method without the forecast, with a
95% interval below zero.  The score is the width of the range plus a penalty for
every miss, so neither very wide nor very narrow ranges can win.

Risk rule: holding less always loses less, so the worst fall is compared with the
same amounts held at other times (slides, as in rules_verdict.py).  It limits
losses if fewer than 5% of slides fall as little, counting the best of the three
versions.  Costs are 0.1% of the money moved.  The money not held earns nothing,
or the US three-month rate in the "with interest" column.

    python risk_verdict.py            # Bitcoin, SPY and eleven other assets
"""

import numpy as np
import pandas as pd

from progress import track
from range_verdict import interval
from risk_plan import horizons, range_score, risk_plan
from rules_verdict import ASSETS, chance_of_luck, load
from trading_rules import daily_profit, year_length, yearly_figures

OTHERS = ["QQQ", "IWM", "EFA", "EEM", "EWJ", "ETH-USD", "LTC-USD", "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD"]
RULES = ["trend", "size", "both"]


def test_range(candles: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for name, days in horizons(candles.index).items():
        ours, plain = (range_score(candles, days, f).dropna() for f in (True, False))
        low, high = interval((ours["score"] - plain["score"]).to_numpy()[None, :])
        yearly = ours["inside"].groupby(ours.index.year).mean() * 100
        rows[name] = {
            "inside_%": ours["inside"].mean() * 100, "worst_year_%": yearly.min(), "best_year_%": yearly.max(),
            "score": ours["score"].mean(), "without_forecast": plain["score"].mean(),
            "gap_low": low, "gap_high": high,
        }
    return pd.DataFrame(rows).T


def test_rule(candles: pd.DataFrame, rate: pd.Series) -> pd.DataFrame:
    close = candles["Close"].astype(float)
    plan = risk_plan(candles).iloc[:-1]
    returns = (close.shift(-1) / close - 1)[plan.index].to_numpy()
    year = year_length(candles.index)
    interest = rate.reindex(plan.index, method="ffill").to_numpy() / 100 / year
    rows = {}
    for name in [*RULES, "hold"]:
        held = np.ones(len(plan)) if name == "hold" else plan[name].to_numpy()
        profit = daily_profit(held, returns)
        rows[name] = {
            **yearly_figures(profit, year),
            "with_interest": yearly_figures(profit + (1 - held) * interest, year)["yearly_return"],
            "held_%": held.mean() * 100, "switches_a_year": np.abs(np.diff(held)).sum() / len(held) * year,
        }
    luck = chance_of_luck(plan[RULES].to_numpy(), returns).set_index(pd.Index(RULES))
    return pd.DataFrame(rows).T.join(luck[["fall_alone", "fall_of_all", "return_alone"]])


def main() -> None:
    jobs = {**ASSETS, **{t: "1990-01-01" for t in OTHERS}, "^IRX": "1990-01-01"}
    prices = {t: load(t, start) for t, start in track(jobs.items(), len(jobs), "Downloading")}
    rate = prices.pop("^IRX")["Close"]
    results = {t: (test_range(c), test_rule(c, rate), risk_plan(c).index[0])
               for t, c in track(prices.items(), len(prices), "Testing")}
    pd.set_option("display.width", 220)
    for ticker in ASSETS:
        ranges, rule, start = results[ticker]
        print(f"\n=== {ticker}: does the price stay in the likely range? ===\n{ranges.round(2).to_string()}")
        works = ranges["inside_%"].between(75, 85) & (ranges["gap_high"] < 0)
        for name, ok in works.items():
            print(f"VERDICT, next {name}:", "works" if ok else "not shown to work")
        print(f"\n=== {ticker} from {start.date()}: the risk rule ===\n{rule.round(3).to_string()}")
        passed = [r for r in RULES if rule.loc[r, "fall_of_all"] < 0.05]
        print("VERDICT, limits losses:", ", ".join(passed) or "none shown")
    print("\n=== Other assets ===")
    print(pd.DataFrame({t: {
        "day_in_%": g.loc["day", "inside_%"], "week_in_%": g.loc["week", "inside_%"],
        "day_better": g.loc["day", "gap_high"] < 0, "week_better": g.loc["week", "gap_high"] < 0,
        "hold_fall": r.loc["hold", "worst_fall"], "trend_fall": r.loc["trend", "worst_fall"],
        "both_fall": r.loc["both", "worst_fall"], "hold_year": r.loc["hold", "yearly_return"],
        "trend_year": r.loc["trend", "yearly_return"], "both_year": r.loc["both", "yearly_return"],
        "both_luck": r.loc["both", "fall_alone"],
    } for t, (g, r, _) in results.items() if t in OTHERS}).T.to_string(float_format=lambda v: f"{v:.2f}"))


if __name__ == "__main__":
    main()
