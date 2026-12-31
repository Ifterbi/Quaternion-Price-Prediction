"""
Buy and sell signals from a quaternion LSTM fed with four technical indicators.

Each day is one quaternion: RSI, ADX, ATR and relative volume (indicators.py).
The model gives the chance that the price is higher ``HORIZON`` days later.
Above 50% is "buy", otherwise "sell".

It is tested on eight yearly periods, each predicted by models trained only on
earlier days, against:

    lstm  an ordinary LSTM with about as many weights
    line  a logistic regression on the day's four indicators, no history
    base  no indicators: always the share of rising days in the training data

Fixed in advance, using log loss (lower is better) and 95% intervals that must
exclude zero: the signals carry information only if "qnn" beats "base"; the
quaternion layer is worth using only if "qnn" also beats "lstm" and "line".

The trading figures hold Bitcoin the day after a buy and cash the day after a
sell, paying ``COST`` for every switch.

    python signal_qnn.py             # train everything, then summarise
    python signal_qnn.py --summary   # summarise the saved results
"""

import argparse
import os

import numpy as np
import pandas as pd

import config
import sentiment_qnn
from indicators import WARM_UP, compute_indicators
from range_verdict import PERIOD_STARTS, SEEDS, interval, load_candles, run_jobs

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "signal_qnn.csv")
HORIZON = 5
COST = 0.001
MODELS = ["qnn", "lstm"]
SIMPLE = ["line", "base"]

_candles = _inputs = None  # Set in each worker.


def _init_worker(candles, inputs=None):
    """*inputs*: daily columns, in fours, to use instead of the indicators."""
    global _candles, _inputs
    _candles, _inputs = candles, inputs


def split_rows(index: pd.DatetimeIndex, period: int, warm_up: int = WARM_UP) -> tuple[np.ndarray, np.ndarray]:
    """Days on which to decide: for training, and in the test period."""
    start = index.searchsorted(pd.Timestamp(PERIOD_STARTS[period]))
    end = len(index)
    if period + 1 < len(PERIOD_STARTS):
        end = index.searchsorted(pd.Timestamp(PERIOD_STARTS[period + 1]))
    first = warm_up + sentiment_qnn.SEQUENCE_LENGTH - 1
    # A training day's outcome must be known before the test period starts.
    return np.arange(first, start - HORIZON), np.arange(start, min(end, len(index) - HORIZON))


def prepare(period: int):
    """Scaled inputs, outcomes (1 = higher after HORIZON days), and the rows."""
    if _inputs is None:
        values, warm_up = compute_indicators(_candles).to_numpy(), WARM_UP
    else:
        values = _inputs.to_numpy(dtype=float)
        warm_up = int(np.isfinite(values).all(axis=1).argmax())
    train, test = split_rows(_candles.index, period, warm_up)
    close = _candles["Close"].to_numpy(dtype=float)
    rose = np.zeros(len(close))
    rose[:-HORIZON] = close[HORIZON:] > close[:-HORIZON]
    known = values[warm_up:test[0]]
    return (values - known.mean(axis=0)) / known.std(axis=0), rose, train, test


def result_frame(model, period, seed, test, rose, chance) -> pd.DataFrame:
    close = _candles["Close"].to_numpy(dtype=float)
    return pd.DataFrame({
        "model": model, "period": period, "seed": seed,
        "date": _candles.index[test].strftime("%Y-%m-%d"),
        "chance": chance, "rose": rose[test],
        "next_return": close[test + 1] / close[test] - 1,
    })


def run_one(kind: str, period: int, seed: int) -> pd.DataFrame:
    """Train one model and give a chance for every day of one test period."""
    import tensorflow as tf

    values, rose, train, test = prepare(period)
    steps = np.arange(1 - sentiment_qnn.SEQUENCE_LENGTH, 1)  # Ends on the day itself.
    windows = {name: values[rows[:, None] + steps].astype("float32")
               for name, rows in (("train", train), ("test", test))}

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(100 * period + seed)
    model = sentiment_qnn.build_model(kind, values.shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True), jit_compile=False,
    )
    # Its last layer starts at zero, so this bias makes it start as "base".
    share = rose[train].mean()
    model.layers[-1].bias.assign([np.log(share / (1 - share))])
    stop = tf.keras.callbacks.EarlyStopping(patience=sentiment_qnn.PATIENCE, restore_best_weights=True)
    # validation_split takes the most recent days.
    model.fit(
        windows["train"], rose[train], validation_split=config.VALIDATION_SPLIT,
        epochs=sentiment_qnn.MAX_EPOCHS, batch_size=config.BATCH_SIZE, callbacks=[stop], verbose=0,
    )
    logits = model.predict(windows["test"], batch_size=512, verbose=0)[:, 0].astype(float)
    return result_frame(kind, period, seed, test, rose, 1 / (1 + np.exp(-logits)))


def run_simple(period: int) -> pd.DataFrame:
    """The two forecasts that need no network."""
    from sklearn.linear_model import LogisticRegression

    values, rose, train, test = prepare(period)
    line = LogisticRegression(C=1e6).fit(values[train], rose[train])
    return pd.concat([
        result_frame("line", period, 0, test, rose, line.predict_proba(values[test])[:, 1]),
        result_frame("base", period, 0, test, rose, rose[train].mean()),
    ])


def run_all(workers: int, make_inputs=None) -> pd.DataFrame:
    candles = load_candles()
    data = (candles, make_inputs(candles) if make_inputs else None)
    _init_worker(*data)
    jobs = [(m, p, s) for p in reversed(range(len(PERIOD_STARTS))) for s in SEEDS for m in MODELS]
    results = [run_simple(p) for p in range(len(PERIOD_STARTS))]
    results += run_jobs(run_one, jobs, workers, _init_worker, data)
    return pd.concat(results).sort_values(["model", "period", "seed", "date"], ignore_index=True)


# ── Summary ───────────────────────────────────


def ranking_skill(chance: np.ndarray, rose: np.ndarray) -> float:
    """How often a rising day was given a higher chance than a falling one (AUC)."""
    ranks = pd.Series(chance).rank().to_numpy()
    ups = rose.sum()
    return float((ranks[rose == 1].sum() - ups * (ups + 1) / 2) / (ups * (len(rose) - ups)))


def daily_profit(chance: np.ndarray, next_return: np.ndarray) -> np.ndarray:
    """Daily return of following the signals, after costs.  Starts in cash."""
    holding = (chance > 0.5).astype(float)
    return holding * next_return - COST * np.abs(np.diff(holding, prepend=0))


def trading_figures(profit: np.ndarray) -> dict:
    value = np.cumprod(1 + profit)
    peak = np.maximum.accumulate(np.maximum(value, 1))
    return {
        "yearly_return": (value[-1] ** (365 / len(profit)) - 1) * 100,
        "sharpe": profit.mean() / profit.std() * 365 ** 0.5 if profit.std() else 0.0,
        "worst_fall": (value / peak - 1).min() * 100,
    }


def summarise(results: pd.DataFrame) -> dict:
    df = results.assign(loss=-np.log(np.where(results["rose"] == 1, results["chance"], 1 - results["chance"])))
    table = df.pivot_table(index="period", columns="model", values="loss")
    loss, scores, profits = {}, {}, {}
    for model, rows in df.groupby("model"):
        grid = {c: rows.pivot(index="seed", columns="date", values=c).to_numpy()
                for c in ("loss", "chance", "rose", "next_return")}
        loss[model] = grid["loss"]
        profits[model] = np.array([daily_profit(c, r) for c, r in zip(grid["chance"], grid["next_return"])])
        # The average over seeds of each figure, not the figure of an average.
        scores[model] = pd.DataFrame([{
            "log_loss": l.mean(), "ranking": ranking_skill(c, u),
            "right_%": ((c > 0.5) == (u == 1)).mean() * 100, "buy_%": (c > 0.5).mean() * 100,
            **trading_figures(p),
        } for l, c, u, p in zip(grid["loss"], grid["chance"], grid["rose"], profits[model])]).mean()
        held = grid["next_return"][0]
    scores["hold"] = pd.Series(trading_figures(held))

    gaps = {}
    for other in ("base", "lstm", "line"):
        gap = loss["qnn"] - loss[other]
        gaps[other] = {"mean": float(gap.mean()), "interval": interval(gap),
                       "periods_better": int((table["qnn"] < table[other]).sum())}
    over_holding = (profits["qnn"] - held) * 100
    return {
        "losses": table, "scores": pd.DataFrame(scores).T, "gaps": gaps,
        "over_holding": {"mean": float(over_holding.mean()), "interval": interval(over_holding)},
        "informative": gaps["base"]["interval"][1] < 0,
        "layer_worth_it": all(gaps[o]["interval"][1] < 0 for o in ("lstm", "line")),
    }


def print_summary(results: pd.DataFrame) -> None:
    s = summarise(results)
    print("\n=== Log loss per year (lower is better) ===")
    print(s["losses"].rename(index=lambda p: PERIOD_STARTS[p][:4])[[*MODELS, *SIMPLE]].round(4).to_string())
    print(f"\n=== All days: price higher after {HORIZON} days? ===")
    print(s["scores"].loc[[*MODELS, *SIMPLE, "hold"]].round(3).to_string())
    print()
    for other, g in s["gaps"].items():
        low, high = g["interval"]
        print(f"qnn minus {other}: {g['mean']:+.4f} (95% {low:+.4f} to {high:+.4f}), "
              f"better in {g['periods_better']} of {len(s['losses'])} periods")
    low, high = s["over_holding"]["interval"]
    print(f"qnn trading minus holding, % per day: {s['over_holding']['mean']:+.3f} (95% {low:+.3f} to {high:+.3f})")
    print("VERDICT: the signals", "carry information" if s["informative"] else "are not shown to carry information")
    print("VERDICT: the quaternion layer is", "worth using" if s["layer_worth_it"] else "not shown to be worth using")


def main(description: str = __doc__, path: str = RESULTS_PATH, make_inputs=None) -> None:
    parser = argparse.ArgumentParser(description=description.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=6, help="models trained at once")
    args = parser.parse_args()
    if args.summary:
        results = pd.read_csv(path)
    else:
        results = run_all(args.workers, make_inputs)
        results.to_csv(path, index=False)
    print_summary(results)


if __name__ == "__main__":
    main()
