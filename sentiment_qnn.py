"""
A quaternion LSTM that predicts the next close from four numbers a day.

Each day is one quaternion:

    w  current price      close, relative to its 30-day average
    x  forecast high      tomorrow's expected high, relative to the close
    y  forecast low       tomorrow's expected low, relative to the close
    z  sentiment          the language model's score of the day's headlines

Prices are relative because raw levels are nearly the same number three times.

The test follows sentiment_verdict.py, with its periods, seeds and rule: the
model is trained with sentiment ("news"), with sentiment left neutral ("none")
and with it on the wrong days ("shuffled").  Sentiment passes only if the daily
error is lower than both "none" and "copy today's close", with 95% intervals
that exclude zero.  An ordinary LSTM with about as many weights is trained the
same way, to show whether the quaternion layer matters.

    python sentiment_qnn.py             # train everything, then summarise
    python sentiment_qnn.py --summary   # summarise the saved results
"""

import argparse
import os

import numpy as np
import pandas as pd

import config
from price_bounds import forecast_bounds
from range_verdict import interval, load_candles, run_jobs
from sentiment_verdict import ARMS, END, PERIOD_STARTS, SEEDS, print_summary

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "sentiment_qnn.csv")
MODELS = ["qnn", "lstm"]
INPUTS = ["price", "high", "low", "sentiment"]
PRICE_WINDOW = 30
SEQUENCE_LENGTH = config.SEQUENCE_LENGTH
QUATERNION_UNITS = 8  # 1,313 weights in the whole model.
REAL_UNITS = 16       # 1,361 weights.
MAX_EPOCHS = 200
PATIENCE = 15

_inputs = _close = None  # Set in each worker.


def _init_worker(inputs, close):
    global _inputs, _close
    _inputs, _close = inputs, close


def daily_inputs(candles: pd.DataFrame, sentiment: pd.Series) -> pd.DataFrame:
    """The four inputs for each day of *sentiment*, known at that day's close.

    *candles* should start well before *sentiment*, so the bounds have history.
    """
    close = candles["Close"]
    bounds = forecast_bounds(candles)
    return pd.DataFrame({
        "price": np.log(close / close.rolling(PRICE_WINDOW).mean()),
        "high": np.log(bounds["high"] / close),
        "low": np.log(bounds["low"] / close),
    }).loc[sentiment.index].assign(sentiment=sentiment)[INPUTS]


def build_model(kind: str, columns: int = len(INPUTS)):
    import tensorflow as tf
    from quaternion_lstm import QuaternionLSTM

    layers = tf.keras.layers
    model = tf.keras.Sequential([
        layers.Input((SEQUENCE_LENGTH, columns)),
        QuaternionLSTM(QUATERNION_UNITS) if kind == "qnn" else layers.LSTM(REAL_UNITS, unroll=True),
        layers.Dropout(config.DROPOUT_RATE),
        # Zero weights start it at "no change from today".
        layers.Dense(1, kernel_initializer="zeros"),
    ], name=kind)
    model.compile(optimizer=tf.keras.optimizers.Adam(config.LEARNING_RATE), loss="mse", jit_compile=False)
    return model


def run_one(kind: str, arm: str, period: int, seed: int) -> pd.DataFrame:
    """Train one model and predict every close of one test period."""
    import tensorflow as tf

    index, close = _inputs.index, _close.to_numpy(dtype=float)
    bounds = PERIOD_STARTS + [str((pd.Timestamp(END) + pd.Timedelta(days=1)).date())]
    start, end = (index.searchsorted(pd.Timestamp(bounds[p])) for p in (period, period + 1))
    train, test = np.arange(SEQUENCE_LENGTH, start), np.arange(start, end)

    # Scale with days before the test period only.
    values = _inputs.to_numpy(dtype=float)
    values = (values - values[:start].mean(axis=0)) / values[:start].std(axis=0)
    if arm == "none":
        values[:, 3] = 0
    elif arm == "shuffled":
        values[:end, 3] = np.random.default_rng(seed).permutation(values[:end, 3])
    windows = values[np.arange(end)[:, None] + np.arange(-SEQUENCE_LENGTH, 0)].astype("float32")
    change = np.diff(np.log(close), prepend=np.nan)  # change[t]: from close t-1 to close t.
    scale = change[train].std()

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model(kind)
    stop = tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    # validation_split takes the most recent days.
    model.fit(
        windows[train], change[train] / scale, validation_split=config.VALIDATION_SPLIT,
        epochs=MAX_EPOCHS, batch_size=config.BATCH_SIZE, callbacks=[stop], verbose=0,
    )
    predicted = model.predict(windows[test], batch_size=512, verbose=0)[:, 0] * scale
    return pd.DataFrame({
        "model": kind, "arm": arm, "period": period, "seed": seed,
        "date": index[test].strftime("%Y-%m-%d"),
        "today": close[test - 1], "actual": close[test],
        "predicted": close[test - 1] * np.exp(predicted),
    })


def load_inputs() -> tuple[pd.DataFrame, pd.Series]:
    """The four inputs and the close, for every day the stored news covers."""
    from sentiment_features import news_candles

    candles = load_candles().loc[:END]
    covered, features = news_candles(candles.loc[config.DEFAULT_START_DATE:])
    return daily_inputs(candles, features["sentiment_mean"]), covered["Close"]


def run_all(workers: int) -> pd.DataFrame:
    """Train every combination."""
    jobs = [(m, a, p, s) for p in reversed(range(len(PERIOD_STARTS)))
            for m in MODELS for s in SEEDS for a in ARMS]
    results = run_jobs(run_one, jobs, workers, _init_worker, load_inputs())
    return pd.concat(results).sort_values(["model", "arm", "period", "seed", "date"], ignore_index=True)


def layer_gap(results: pd.DataFrame) -> tuple[float, tuple[float, float]]:
    """Error of the quaternion model minus the ordinary LSTM's, both with sentiment."""
    news = results[results["arm"] == "news"]
    error = (news["predicted"] / news["actual"] - 1).abs() * 100
    by_model = [error[news["model"] == m].groupby([news["seed"], news["date"]]).first().unstack().to_numpy()
                for m in MODELS]
    gap = by_model[0] - by_model[1]
    return float(gap.mean()), interval(gap)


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
    mean, (low, high) = layer_gap(results)
    print(f"\nqnn minus lstm, both with news: {mean:+.3f} (95% {low:+.3f} to {high:+.3f})")


if __name__ == "__main__":
    main()
