"""
Does a quaternion LSTM forecast tomorrow's price range better?

The range is log(high / low) of the next daily candle.  Each step of the input
holds three candles that end that day (1, 7 and 30 days long).  One candle is
one quaternion: body, upper wick, lower wick, relative volume.

Three models, on eight yearly test periods and several seeds:

    quaternion  a quaternion LSTM, one candle per quaternion
    regrouped   the same model with the 12 inputs grouped at random, a new
                grouping for every run
    real        an ordinary LSTM with the same number of weights

Two simple forecasts put the errors in context: "copy", tomorrow's range equals
today's, and "har", a straight-line fit on the average range of the last 1, 7
and 30 days.

Each period is predicted by models trained only on the days before it.  Fixed in
advance: the quaternion structure helps only if its squared error on the log of
the range is lower than both "real" and "regrouped", with 95% intervals that
exclude zero.  It is worth using only if it also beats "har" in the same way.

    python range_verdict.py             # train everything, then summarise
    python range_verdict.py --summary   # summarise the saved results
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import config
from progress import track

TICKER = "BTC-USD"
RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "range_verdict.csv")
FIRST_DAY = "2014-09-17"
PERIOD_STARTS = [f"{year}-01-01" for year in range(2019, 2027)]
END = "2026-12-28"  # The last finished candle when this test was set up.

SPANS = [1, 7, 30]  # Days per candle.
PARTS = ["body", "upper", "lower", "volume"]
VOLUME_WINDOW = 90
SEQUENCE_LENGTH = 30

ARMS = ["quaternion", "regrouped", "real"]
SIMPLE = ["har", "copy"]
SEEDS = [1, 2, 3, 4, 5, 6]
QUATERNION_UNITS = 16  # 5,185 weights in the whole model.
REAL_UNITS = 30        # 5,191 weights.
MAX_EPOCHS = 200
PATIENCE = 15
BLOCK_DAYS = 20
JOBS_PER_WORKER = 10

_candles = None  # Set in each worker.


def _init_worker(candles):
    global _candles
    _candles = candles


# ── Data ──────────────────────────────────────


def candle_shapes(candles: pd.DataFrame) -> pd.DataFrame:
    """Four columns per candle length.  Row t uses only days up to and including t."""
    usual_volume = candles["Volume"].rolling(VOLUME_WINDOW).mean()
    columns = {}
    for days in SPANS:
        open_ = candles["Open"].shift(days - 1)
        close = candles["Close"]
        high = candles["High"].rolling(days).max()
        low = candles["Low"].rolling(days).min()
        top, bottom = np.maximum(open_, close), np.minimum(open_, close)
        shape = [
            np.log(close / open_), np.log(high / top), np.log(bottom / low),
            np.log(candles["Volume"].rolling(days).mean() / usual_volume),
        ]
        columns.update({f"{part}_{days}d": values for part, values in zip(PARTS, shape)})
    return pd.DataFrame(columns)


def log_range(candles: pd.DataFrame) -> pd.Series:
    """Log of each day's range.  The log keeps a few wild days from dominating."""
    return np.log(np.log(candles["High"] / candles["Low"]))


def target_rows(candles: pd.DataFrame, period: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the days to predict: for training, and in the test period."""
    first = VOLUME_WINDOW - 1 + SEQUENCE_LENGTH
    start = candles.index.searchsorted(pd.Timestamp(PERIOD_STARTS[period]))
    end = len(candles)
    if period + 1 < len(PERIOD_STARTS):
        end = candles.index.searchsorted(pd.Timestamp(PERIOD_STARTS[period + 1]))
    return np.arange(first, start), np.arange(start, end)


def windows(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """For each row, the ``SEQUENCE_LENGTH`` rows before it."""
    return values[rows[:, None] + np.arange(-SEQUENCE_LENGTH, 0)].astype("float32")


def random_grouping(seed: int) -> np.ndarray:
    """A column order in which no quaternion has three parts of one candle."""
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(SPANS) * 4)
        candle = order.reshape(-1, 4) // 4
        if max(np.bincount(group).max() for group in candle) <= 2:
            return order


# ── Models ────────────────────────────────────


def build_model(arm: str):
    import tensorflow as tf
    from quaternion_lstm import QuaternionLSTM

    layers = tf.keras.layers
    # Unrolled only for speed; the result is the same.
    recurrent = layers.LSTM(REAL_UNITS, unroll=True) if arm == "real" else QuaternionLSTM(QUATERNION_UNITS)
    model = tf.keras.Sequential([
        layers.Input((SEQUENCE_LENGTH, len(SPANS) * 4)),
        recurrent,
        layers.Dropout(config.DROPOUT_RATE),
        layers.Dense(1),
    ])
    # Compiling with XLA takes longer than it saves on models this small.
    model.compile(optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE), loss="mse", jit_compile=False)
    return model


def result_frame(arm, period, seed, rows, target, predicted, epochs=0) -> pd.DataFrame:
    return pd.DataFrame({
        "arm": arm, "period": period, "seed": seed, "epochs": epochs,
        "date": _candles.index[rows].strftime("%Y-%m-%d"),
        "actual": target[rows], "predicted": predicted,
    })


def run_one(arm: str, period: int, seed: int) -> pd.DataFrame:
    """Train one model and predict every day of one test period."""
    import tensorflow as tf

    train, test = target_rows(_candles, period)
    shapes = candle_shapes(_candles).to_numpy()
    target = log_range(_candles).to_numpy()

    # Scale with days known before the test period only.
    known = shapes[VOLUME_WINDOW - 1:test[0]]
    inputs = (shapes - known.mean(axis=0)) / known.std(axis=0)
    if arm == "regrouped":
        inputs = inputs[:, random_grouping(100 * period + seed)]
    mean, std = target[train].mean(), target[train].std()

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(100 * period + seed)
    model = build_model(arm)
    stop = tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    # validation_split takes the most recent days.
    history = model.fit(
        windows(inputs, train), (target[train] - mean) / std,
        validation_split=config.VALIDATION_SPLIT, epochs=MAX_EPOCHS,
        batch_size=config.BATCH_SIZE, callbacks=[stop], verbose=0,
    )
    predicted = model.predict(windows(inputs, test), batch_size=512, verbose=0)[:, 0] * std + mean
    return result_frame(arm, period, seed, test, target, predicted, len(history.history["loss"]))


def run_simple(period: int) -> pd.DataFrame:
    """The two forecasts that need no network."""
    train, test = target_rows(_candles, period)
    series = log_range(_candles)
    target = series.to_numpy()
    known = np.column_stack(
        [np.ones(len(series))] + [series.rolling(days).mean().shift(1) for days in SPANS])
    weights = np.linalg.lstsq(known[train], target[train], rcond=None)[0]
    return pd.concat([
        result_frame("har", period, 0, test, target, known[test] @ weights),
        result_frame("copy", period, 0, test, target, target[test - 1]),
    ])


def load_candles() -> pd.DataFrame:
    from data_fetcher import fetch_bitcoin_data, get_ohlcv

    # Same ticker twice: another asset's prices must never stand in.
    prices = get_ohlcv(fetch_bitcoin_data(ticker_primary=TICKER, ticker_fallback=TICKER, start=FIRST_DAY))
    return prices.loc[:END]


def run_jobs(function, jobs: list, workers: int, initializer, data: tuple) -> list:
    """Call *function* on every job, using several processes, with a progress bar."""
    # One thread each.  Otherwise numpy sets memory aside for every CPU core in
    # every worker, about 2 GB instead of 0.5 GB.
    for name in ("OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[name] = "1"
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

    def finished():
        # New workers for every batch, because TensorFlow's memory use creeps up.
        # The pool's own max_tasks_per_child can hang once workers are replaced.
        size = workers * JOBS_PER_WORKER
        for first in range(0, len(jobs), size):
            with ProcessPoolExecutor(workers, initializer=initializer, initargs=data) as pool:
                for done in as_completed([pool.submit(function, *job) for job in jobs[first:first + size]]):
                    yield done.result()

    return list(track(finished(), len(jobs), "Training"))


def run_all(workers: int) -> pd.DataFrame:
    """Train every combination."""
    candles = load_candles()
    _init_worker(candles)
    results = [run_simple(p) for p in range(len(PERIOD_STARTS))]
    # Latest periods first: they take longest.
    jobs = [(a, p, s) for p in reversed(range(len(PERIOD_STARTS))) for s in SEEDS for a in ARMS]
    results += run_jobs(run_one, jobs, workers, _init_worker, (candles,))
    return pd.concat(results).sort_values(["arm", "period", "seed", "date"], ignore_index=True)


# ── Summary ───────────────────────────────────


def interval(gaps: np.ndarray, draws: int = 5000) -> tuple[float, float]:
    """95% interval of the mean of *gaps* (seeds x days).

    Resamples seeds, because training is random, and blocks of days, because
    nearby days are alike.
    """
    rng = np.random.default_rng(0)
    seeds, days = gaps.shape
    means = np.empty(draws)
    for n in range(draws):
        starts = rng.integers(0, days, int(np.ceil(days / BLOCK_DAYS)))
        rows = (starts[:, None] + np.arange(BLOCK_DAYS)).ravel()[:days] % days
        means[n] = gaps[rng.integers(0, seeds, seeds)].mean(axis=0)[rows].mean()
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def summarise(results: pd.DataFrame) -> dict:
    """Errors per period, the paired comparisons and the verdict."""
    df = results.assign(error=(results["predicted"] - results["actual"]) ** 2)
    by_seed = {arm: rows.pivot_table(index="seed", columns="date", values="error").to_numpy()
               for arm, rows in df.groupby("arm")}
    table = df.pivot_table(index="period", columns="arm", values="error")
    per_run = df.pivot_table(index=["period", "seed"], columns="arm", values="error")
    gaps = {}
    for other in ("real", "regrouped", *SIMPLE):
        gap = by_seed["quaternion"] - by_seed[other]
        gaps[other] = {
            "mean": float(gap.mean()), "interval": interval(gap),
            "periods_better": int((table["quaternion"] < table[other]).sum()),
            "runs_better": int((per_run["quaternion"] < per_run[other]).sum()) if other in ARMS else None,
        }
    off = (np.exp((df["predicted"] - df["actual"]).abs()) - 1) * 100
    return {
        "errors": table,
        "average": pd.Series({arm: errors.mean() for arm, errors in by_seed.items()}),
        "typical_miss": off.groupby(df["arm"]).median(),
        "epochs": df[df["arm"].isin(ARMS)].groupby("arm")["epochs"].agg(["median", "max"]),
        "gaps": gaps,
        "structure_helps": all(gaps[o]["interval"][1] < 0 for o in ("real", "regrouped")),
        "beats_simple": gaps["har"]["interval"][1] < 0,
    }


def print_summary(results: pd.DataFrame) -> None:
    s = summarise(results)
    order = [*ARMS, *SIMPLE]
    table = s["errors"].rename(index=lambda p: PERIOD_STARTS[p][:4])[order]
    table.loc["all days"] = s["average"][order]
    print("\n=== Squared error on the log of the next day's range (lower is better) ===")
    print(table.round(4).to_string())
    print("typical miss, % of the range:", s["typical_miss"][order].round(1).to_dict())
    print("epochs trained:", s["epochs"].to_dict("index"))
    runs = len(s["errors"]) * results.loc[results["arm"] == "quaternion", "seed"].nunique()
    for other, g in s["gaps"].items():
        low, high = g["interval"]
        print(f"quaternion minus {other}: {g['mean']:+.4f} (95% {low:+.4f} to {high:+.4f}), "
              f"better in {g['periods_better']} of {len(s['errors'])} periods"
              + (f", {g['runs_better']} of {runs} runs" if g["runs_better"] is not None else ""))
    print("VERDICT: the quaternion structure", "helps" if s["structure_helps"] else "is not shown to help")
    print("VERDICT: the quaternion LSTM", "beats" if s["beats_simple"] else "does not beat",
          "the straight-line fit")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=6, help="models trained at once")
    args = parser.parse_args()
    if args.summary:
        results = pd.read_csv(RESULTS_PATH)
    else:
        results = run_all(args.workers)
        results.to_csv(RESULTS_PATH, index=False)
    print_summary(results)


if __name__ == "__main__":
    main()
