"""
A buy and sell oscillator: momentum says which way, the anomaly score how far.

    direction  how strongly the price rose or fell over the last 1, 3 and 12
               months, compared with its usual moves.  Each gives -1 to 1, and the
               three are averaged.  Nothing is trained or tuned.
    size       how large the move over the next five days should be, given how
               unusual today was (anomaly_oscillator.py).  1 is a usual move.  The
               link is a line fitted every day on past days only.

The oscillator is direction * size / 2, kept within -1 and 1, so a perfect trend
scores 0.5 on a usual day and 1 when moves twice as large are expected.  Above
``BUY`` is a buy and below ``-BUY`` a sell, and a trade is closed five days after
the last signal, as in anomaly_oscillator.py.

Fixed in advance, for comparison:

    momentum  direction alone: every day counts as usual
    careful   the opposite sizing: a weaker signal when larger moves are expected
    hold      buying once and holding

Fixed before seeing any result.  The timing is real only if fewer than 5% of
slides do as well, counting the best of the three, on the coins and on the funds.
The sizing helps only if the daily gain over "momentum", after costs, has a 95%
interval above zero on both.  The score sizes moves only if it misses the actual
size by less than the usual size alone does, with an interval below zero on both.

    python momentum_sizing.py   # under a minute; needs anomaly_oscillator.py to have run
"""

import numpy as np
import pandas as pd

import anomaly_oscillator as ao
from anomaly_range import correction
from progress import track
from range_verdict import interval
from trading_rules import year_length

MODELS = ["sized", "momentum", "careful"]
MONTHS = [1, 3, 12]


def momentum(candles: pd.DataFrame) -> pd.Series:
    """-1 (falling) to 1 (rising), known at each day's close."""
    log = np.log(candles["Close"].astype(float))
    spread, year = ao.usual_spread(candles), year_length(candles.index)
    parts = []
    for months in MONTHS:
        days = round(year * months / 12)
        parts.append(np.tanh(log.diff(days) / (spread * days ** 0.5)))
    return sum(parts) / len(parts)


def expected_size(candles: pd.DataFrame, anomaly: pd.Series) -> pd.DataFrame:
    """``size``: the next five days' move compared with usual.  ``move``: the same in %.

    ``plain`` is the move in % without the anomaly score.
    """
    log = np.log(candles["Close"].astype(float))
    usual = ao.usual_spread(candles) * ao.HORIZON ** 0.5
    ratio = (log.shift(-ao.HORIZON) - log).abs() / usual
    size = correction(ratio, anomaly.reindex(candles.index), ao.HORIZON)
    # The average of the outcomes known by each day.
    plain = usual * ratio.shift(ao.HORIZON).expanding(ao.USUAL).mean() * 100
    return pd.DataFrame({"size": size, "move": plain * size, "plain": plain})


def signals(candles: pd.DataFrame, anomaly: pd.Series) -> pd.DataFrame:
    """Every version's oscillator, the direction and the expected move, per day of *anomaly*."""
    direction, sizes = momentum(candles), expected_size(candles, anomaly)
    return sizes.assign(
        direction=direction, anomaly=anomaly.reindex(candles.index),
        sized=(direction * sizes["size"] / 2).clip(-1, 1),
        momentum=direction / 2,
        careful=(direction / sizes["size"] / 2).clip(-1, 1),
    ).reindex(anomaly.index[anomaly.index.isin(candles.index)])


def live_signals(candles: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """The app's signals, from the first tested day to the newest candle."""
    out = signals(candles, ao.live_signals(candles, ticker)["anomaly"])
    return out[out["direction"].notna() & out["move"].notna()]


def test_sizes(results: pd.DataFrame) -> dict:
    """Average miss of the expected move, with and without the score, in % of the usual move."""
    known = results.dropna(subset=["actual", "move", "plain"])
    usual = known.groupby("ticker")["actual"].transform("mean")
    miss = {v: (known[v] - known["actual"]).abs() / usual * 100 for v in ("move", "plain")}
    daily = (miss["move"] - miss["plain"]).groupby(known["date"]).mean().to_numpy()
    top = known["anomaly"] > 0.9
    return {"with_score": miss["move"].mean(), "without": miss["plain"].mean(), "gap": interval(daily[None, :]),
            "actual_on_unusual": (known["actual"] / usual)[top].mean(), "expected_on_unusual": known["size"][top].mean(),
            "actual_on_others": (known["actual"] / usual)[~top].mean()}


def run_all() -> pd.DataFrame:
    from rules_verdict import load

    saved = pd.read_csv(ao.RESULTS_PATH, parse_dates=["date"],
                        usecols=["ticker", "date", "period", "anomaly", "abnormal", "ahead", "next_return"])
    tickers, frames = sum(ao.GROUPS.values(), []), []
    for ticker in track(tickers, len(tickers), "Testing"):
        candles = load(ticker, ao.FIRST_DAY)
        rows = saved[saved["ticker"] == ticker].set_index("date")
        log = np.log(candles["Close"].astype(float))
        actual = (log.shift(-ao.HORIZON) - log).abs() * 100
        out = signals(candles, rows["anomaly"]).drop(columns="anomaly")
        frames.append(rows.join(out).assign(actual=actual).reset_index())
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    results = run_all()
    pd.set_option("display.width", 220)
    timing, sizing, sized = [], [], []
    for group, tickers in ao.GROUPS.items():
        for name, chosen in ((tickers[0], tickers[:1]), (f"all {len(tickers)} {group}, equal parts", tickers)):
            s = ao.summarise(results, chosen, MODELS)
            print(f"\n=== {name} from {ao.PERIODS[group][0]}, after costs ===")
            print(s["table"].round(2).to_string())
            print("\nprofit per period, %:")
            print(s["periods"][["sized, both ways", "sized, long only", "momentum, long only", "hold"]]
                  .rename(index=lambda p: ao.PERIODS[group][p][:4]).round(1).to_string())
            print("\nhow often luck does as well (alone, and as the best of three):")
            print(s["luck"].round(3).to_string())
            for days, k in s["skill"].items():
                print(f"momentum's ranking skill on {k['days']} {days}: {k['skill']:.3f} (0.5 is chance)")
            for way in ("both ways", "long only"):
                gain = interval((s["daily"][f"sized, {way}"] - s["daily"][f"momentum, {way}"])[None, :] * 100)
                for other, (low, high) in (("momentum", gain), ("holding", s["gaps"][f"sized, {way}"])):
                    print(f"sized minus {other}, {way}, % a day: 95% {low:+.3f} to {high:+.3f}")
                if way == "both ways":
                    helps = gain[0] > 0
        timing.append(s["timing_real"])
        sizing.append(helps)
        m = test_sizes(results[results["ticker"].isin(tickers)])
        sized.append(m["gap"][1] < 0)
        print(f"\nsize of the next five days' move, {group}: average miss {m['with_score']:.1f}% of a usual move with the "
              f"score, {m['without']:.1f}% without (gap 95% {m['gap'][0]:+.2f} to {m['gap'][1]:+.2f})")
        print(f"after the most unusual tenth of days moves were {m['actual_on_unusual']:.2f} times the usual "
              f"(expected {m['expected_on_unusual']:.2f}), after others {m['actual_on_others']:.2f}")
    print("\nVERDICT: the timing is", "real" if all(timing) else "not shown to be better than luck")
    print("VERDICT: sizing by anomalies", "improves" if all(sizing) else "is not shown to improve", "momentum's trades")
    print("VERDICT: the anomaly score", "helps" if all(sized) else "is not shown to help", "to size moves")


if __name__ == "__main__":
    main()
