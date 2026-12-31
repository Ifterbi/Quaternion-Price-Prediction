"""
Can a model choose the four best inputs for the quaternion LSTM?

The chooser (feature_chooser.py) picks four of the 40 values in feature_pool.py,
using training days only.  A new quaternion LSTM is then trained on just those
four.  It is done for two questions:

    direction  is the price higher in 5 days?        (log loss)
    range      how wide is the next day's range?     (squared error of its log)

and compared with

    random  a quaternion LSTM on four values picked at random
    all     a quaternion LSTM on all 40 values
    lstm    an ordinary LSTM on the chosen four
    simple  no network: the share of rising days in training for direction, a
            straight line on the last 1, 7 and 30 days' ranges for range

Periods are those of sentiment_verdict.py, as news scores end in February 2025.
Fixed in advance, with 95% intervals that must exclude zero: choosing helps if
"chosen" has a lower error than "random"; the result is useful only if it also
has a lower error than "simple".

    python chooser_verdict.py             # train everything, then summarise
    python chooser_verdict.py --summary   # summarise the saved results
"""

import argparse
import os

import numpy as np
import pandas as pd

import config
import sentiment_qnn
from feature_pool import RANGES, load_pool
from range_verdict import interval, log_range, run_jobs
from sentiment_verdict import END, PERIOD_STARTS, SEEDS

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "chooser_verdict.csv")
HORIZONS = {"direction": 5, "range": 1}
ARMS = ["chosen", "random", "all", "lstm"]

_candles = _pool = None  # Set in each worker.


def _init_worker(candles, pool):
    global _candles, _pool
    _candles, _pool = candles, pool


def outcomes(target: str) -> np.ndarray:
    """What happened after each day of the pool."""
    if target == "direction":
        close = _candles["Close"]
        after = close.shift(-HORIZONS[target])
        result = (after > close).astype(float).where(after.notna())
    else:
        result = log_range(_candles).shift(-1)
    return result.loc[_pool.index].to_numpy()


def split_rows(target: str, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Days on which to predict: for training, and in the test period."""
    bounds = PERIOD_STARTS + [str((pd.Timestamp(END) + pd.Timedelta(days=1)).date())]
    start, end = (_pool.index.searchsorted(pd.Timestamp(bounds[p])) for p in (period, period + 1))
    # A training day's outcome must be known before the test period starts.
    return np.arange(sentiment_qnn.SEQUENCE_LENGTH - 1, start - HORIZONS[target]), np.arange(start, end)


def fit_predict(kind, train_x, train_y, test_x, binary: bool, seed: int) -> np.ndarray:
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = sentiment_qnn.build_model(kind, train_x.shape[-1])
    if binary:
        model.compile(
            optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE),
            loss=tf.keras.losses.BinaryCrossentropy(from_logits=True), jit_compile=False)
        share = train_y.mean()
        model.layers[-1].bias.assign([np.log(share / (1 - share))])
    stop = tf.keras.callbacks.EarlyStopping(patience=sentiment_qnn.PATIENCE, restore_best_weights=True)
    # validation_split takes the most recent days.
    model.fit(train_x, train_y, validation_split=config.VALIDATION_SPLIT, epochs=sentiment_qnn.MAX_EPOCHS,
              batch_size=config.BATCH_SIZE, callbacks=[stop], verbose=0)
    out = model.predict(test_x, batch_size=512, verbose=0)[:, 0].astype(float)
    return 1 / (1 + np.exp(-out)) if binary else out


def simple_forecast(target: str, train: np.ndarray, test: np.ndarray, outcome: np.ndarray) -> np.ndarray:
    if target == "direction":
        return np.full(len(test), outcome[train].mean())
    known = np.column_stack([np.ones(len(_pool)), _pool[RANGES]])
    return known[test] @ np.linalg.lstsq(known[train], outcome[train], rcond=None)[0]


def run_one(target: str, period: int, seed: int) -> pd.DataFrame:
    """Choose four values, then train and test every arm on one period."""
    import tensorflow as tf
    from feature_chooser import SLOTS, choose

    binary = target == "direction"
    train, test = split_rows(target, period)
    outcome = outcomes(target)
    # Scale with days known before the test period only.
    values = _pool.to_numpy(dtype=float)
    values = (values - values[:test[0]].mean(axis=0)) / values[:test[0]].std(axis=0)
    steps = np.arange(1 - sentiment_qnn.SEQUENCE_LENGTH, 1)  # Ends on the day itself.
    train_x, test_x = (values[rows[:, None] + steps].astype("float32") for rows in (train, test))
    mean, std = (0, 1) if binary else (outcome[train].mean(), outcome[train].std())
    train_y = (outcome[train] - mean) / std

    number = 100 * period + seed
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(number)
    chosen = choose(train_x, train_y, binary, sentiment_qnn.QUATERNION_UNITS)
    at_random = np.random.default_rng(number).permutation(values.shape[1])[:SLOTS].tolist()

    predictions = {"simple": (simple_forecast(target, train, test, outcome), [])}
    for arm, kind, columns in (
        ("chosen", "qnn", chosen), ("random", "qnn", at_random),
        ("all", "qnn", list(range(values.shape[1]))), ("lstm", "lstm", chosen),
    ):
        out = fit_predict(kind, train_x[..., columns], train_y, test_x[..., columns], binary, number)
        predictions[arm] = (out * std + mean, columns if arm != "all" else [])
    return pd.concat([
        pd.DataFrame({
            "target": target, "arm": arm, "period": period, "seed": seed,
            "date": _pool.index[test].strftime("%Y-%m-%d"),
            "actual": outcome[test], "predicted": predicted,
            "inputs": "|".join(_pool.columns[columns]),
        }) for arm, (predicted, columns) in predictions.items()
    ])


def run_all(workers: int) -> pd.DataFrame:
    jobs = [(t, p, s) for p in reversed(range(len(PERIOD_STARTS))) for s in SEEDS for t in HORIZONS]
    results = run_jobs(run_one, jobs, workers, _init_worker, load_pool())
    return pd.concat(results).sort_values(["target", "arm", "period", "seed", "date"], ignore_index=True)


# ── Summary ───────────────────────────────────


def errors(rows: pd.DataFrame, target: str) -> pd.Series:
    if target == "range":
        return (rows["predicted"] - rows["actual"]) ** 2
    return -np.log(np.where(rows["actual"] == 1, rows["predicted"], 1 - rows["predicted"]))


def summarise(results: pd.DataFrame) -> dict:
    out = {}
    for target, rows in results.groupby("target"):
        rows = rows.assign(error=errors(rows, target))
        by_arm = {arm: r.pivot(index="seed", columns="date", values="error").to_numpy()
                  for arm, r in rows.groupby("arm")}
        table = rows.pivot_table(index="period", columns="arm", values="error")
        gaps = {}
        for other in ("random", "all", "lstm", "simple"):
            gap = by_arm["chosen"] - by_arm[other]
            gaps[other] = {"mean": float(gap.mean()), "interval": interval(gap),
                           "periods_better": int((table["chosen"] < table[other]).sum())}
        picks = rows[rows["arm"] == "chosen"].groupby(["period", "seed"])["inputs"].first()
        out[target] = {
            "errors": table, "average": pd.Series({a: e.mean() for a, e in by_arm.items()}),
            "gaps": gaps, "runs": len(picks), "picks": picks.str.split("|").explode().value_counts(),
            "choosing_helps": gaps["random"]["interval"][1] < 0,
            "useful": gaps["simple"]["interval"][1] < 0,
        }
    return out


def print_summary(results: pd.DataFrame) -> None:
    order = [*ARMS, "simple"]
    for target, s in summarise(results).items():
        print(f"\n=== {target}: average error (lower is better) ===")
        table = s["errors"].rename(index=lambda p: f"from {PERIOD_STARTS[p]}")[order]
        table.loc["all days"] = s["average"][order]
        print(table.round(4).to_string())
        for other, g in s["gaps"].items():
            low, high = g["interval"]
            print(f"chosen minus {other}: {g['mean']:+.4f} (95% {low:+.4f} to {high:+.4f}), "
                  f"better in {g['periods_better']} of {len(s['errors'])} periods")
        print(f"picked most, of {s['runs']} runs:",
              ", ".join(f"{name} {n}" for name, n in s["picks"].head(10).items()))
        print("VERDICT: choosing", "helps" if s["choosing_helps"] else "is not shown to help",
              "| the result", "beats" if s["useful"] else "does not beat", "the simple forecast")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=6, help="models trained at once")
    args = parser.parse_args()
    if args.summary:
        results = pd.read_csv(RESULTS_PATH, keep_default_na=False)
    else:
        results = run_all(args.workers)
        results.to_csv(RESULTS_PATH, index=False)
    print_summary(results)


if __name__ == "__main__":
    main()
