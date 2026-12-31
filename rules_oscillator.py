"""
A buy and sell oscillator from a biquaternion network fed with eight trading rules.

Each day is one biquaternion, eight numbers, one per idea (trading_rules.py):

    real part       12-month momentum, 52-week high, 10-month trend, 12-month trend
    imaginary part  reversal, moving averages, RSI/MACD/Bollinger, Fibonacci

The network reads 30 days and gives an oscillator from -1 to 1.  It is trained on
trading profit itself: the growth of money that follows the oscillator, after
costs.  The market's average rise is taken out first, or it would learn to buy
and never sell.  Four networks are trained and their oscillators averaged.

Above ``BUY`` is a buy and below ``-BUY`` a sell.  In between, the last trade
stays open.  A sell either bets on a fall ("both ways") or goes to cash ("long
only").

It trades Bitcoin and SPY over eight periods each, always with networks trained
only on earlier days.  Fixed in advance, for comparison:

    quaternion  a quaternion network of about the same size, two quaternions a day
    lstm        an ordinary LSTM of about the same size
    vote        the average vote of the eight ideas, with no training
    hold        buying once and holding

The timing is real only if fewer than 5% of slides do as well, as in
rules_verdict.py, counting the best of the four.  The signal beats holding only
if the 95% interval of the daily difference, after costs, is above zero.

    python rules_oscillator.py             # train everything, then summarise
    python rules_oscillator.py --summary   # summarise the saved results
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import config
from range_verdict import interval, run_jobs
from trading_rules import (
    COST, WIPED_OUT, compute_eight, compute_vote, daily_profit, year_length, yearly_figures,
)

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "rules_oscillator.csv")
LIVE_FOLDER = os.path.join(config.MODEL_SAVE_DIR, "rules_oscillator")
PERIODS = {
    "BTC-USD": [f"{year}-01-01" for year in range(2019, 2027)],
    "SPY": [f"{year}-01-01" for year in range(2003, 2027, 3)],
}
NETWORKS = ["biquaternion", "quaternion", "lstm"]
MODELS = [*NETWORKS, "vote"]
SEEDS = [1, 2, 3, 4]
BUY = 0.3
SEQUENCE_LENGTH = 30
# These two were chosen on made-up data with a known link, not on prices.
BATCH_DAYS = 32
LEARNING_RATE = 0.01
MAX_EPOCHS = 100
PATIENCE = 10
LIMIT = 5.0  # Scaled inputs are cut off here, so one wild day can't dominate.

_prices = None  # Set in each worker: ticker -> (eight inputs, next day's return).


def _init_worker(prices):
    global _prices
    _prices = prices


# ── Network ───────────────────────────────────


def build_model(kind: str):
    import tensorflow as tf
    from quaternion_lstm import BiquaternionLSTM, QuaternionLSTM

    layers = tf.keras.layers
    recurrent = {
        "biquaternion": lambda: BiquaternionLSTM(4),      # 801 weights in the whole model.
        "quaternion": lambda: QuaternionLSTM(6),          # 889 weights.
        "lstm": lambda: layers.LSTM(10, unroll=True),     # 771 weights.
    }[kind]()
    return tf.keras.Sequential([
        layers.Input((SEQUENCE_LENGTH, 8)),
        recurrent,
        layers.Dropout(config.DROPOUT_RATE),
        layers.Dense(1, kernel_initializer="zeros"),  # Before the tanh.
    ], name=kind)


def lost_growth(returns, raw):
    """Minus the average daily growth of money that follows tanh(raw), after costs.

    The rows of a batch must be neighbouring days.
    """
    import tensorflow as tf

    position = tf.tanh(raw[:, 0])
    growth = tf.math.log1p(tf.maximum(position * returns[:, 0], WIPED_OUT))
    return COST * tf.reduce_mean(tf.abs(position[1:] - position[:-1])) - tf.reduce_mean(growth)


def windows(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The days up to and including each row."""
    return values[rows[:, None] + np.arange(1 - SEQUENCE_LENGTH, 1)].astype("float32")


def scaled(inputs: pd.DataFrame, mean, std) -> np.ndarray:
    return np.clip((inputs.to_numpy(dtype=float) - mean) / std, -LIMIT, LIMIT)


def train(kind: str, inputs: pd.DataFrame, returns: np.ndarray, start: int, seed: int):
    """Train on the days before row *start*.  Returns the model and its scaling."""
    import tensorflow as tf

    first = int(np.isfinite(inputs.to_numpy()).all(axis=1).argmax())
    known = inputs.to_numpy(dtype=float)[first:start]
    mean, std = known.mean(axis=0), known.std(axis=0)
    # The return of the last day before the test period is only known on its first day.
    rows = np.arange(first + SEQUENCE_LENGTH - 1, start - 1)
    x = windows(scaled(inputs, mean, std), rows)
    y = (returns[rows] - returns[rows].mean()).astype("float32")[:, None]
    split = int(len(rows) * (1 - config.VALIDATION_SPLIT))  # The most recent days.

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_model(kind)
    model.compile(optimizer=tf.keras.optimizers.Adam(LEARNING_RATE), loss=lost_growth, jit_compile=False)
    # Days stay in order inside a batch; only the batches are shuffled.
    batches = tf.data.Dataset.from_tensor_slices((x[:split], y[:split])).batch(BATCH_DAYS)
    stop = tf.keras.callbacks.EarlyStopping(patience=PATIENCE, restore_best_weights=True)
    model.fit(
        batches.cache().shuffle(1000), epochs=MAX_EPOCHS, callbacks=[stop], verbose=0,
        validation_data=(x[split:], y[split:]), validation_batch_size=len(rows),
    )
    raw = model.predict(x, batch_size=1024, verbose=0)[:, 0].astype(float)
    # Early stopping can leave a network with tiny outputs.  This gives all the
    # same swing, judged on training days.
    scaling = {"mean": mean.tolist(), "std": std.tolist(),
               "middle": float(raw.mean()), "swing": float(max(raw.std(), 1e-6))}
    return model, scaling


def oscillate(model, scaling: dict, inputs: pd.DataFrame, rows: np.ndarray) -> np.ndarray:
    x = windows(scaled(inputs, scaling["mean"], scaling["std"]), rows)
    raw = model.predict(x, batch_size=1024, verbose=0)[:, 0].astype(float)
    return np.tanh((raw - scaling["middle"]) / scaling["swing"])


# ── Test ──────────────────────────────────────


def run_one(ticker: str, kind: str, period: int, seed: int) -> pd.DataFrame:
    """Train one network and run it over one test period."""
    inputs, returns = _prices[ticker]
    starts = PERIODS[ticker]
    start = inputs.index.searchsorted(pd.Timestamp(starts[period]))
    last = period + 1 == len(starts)
    # The final day has no next return yet.
    end = len(inputs) - 1 if last else inputs.index.searchsorted(pd.Timestamp(starts[period + 1]))
    model, scaling = train(kind, inputs, returns, start, 100 * period + seed)
    if last and kind == "biquaternion":  # The app carries on with these.
        os.makedirs(LIVE_FOLDER, exist_ok=True)
        model.save_weights(os.path.join(LIVE_FOLDER, f"{ticker}_{seed}.weights.h5"))
        with open(os.path.join(LIVE_FOLDER, f"{ticker}_{seed}.json"), "w") as f:
            json.dump(scaling, f)
    rows = np.arange(start, end)
    return pd.DataFrame({
        "ticker": ticker, "model": kind, "period": period, "seed": seed,
        "date": inputs.index[rows].strftime("%Y-%m-%d"),
        "oscillator": oscillate(model, scaling, inputs, rows), "next_return": returns[rows],
    })


def run_all(workers: int) -> pd.DataFrame:
    from rules_verdict import ASSETS, load

    prices, votes = {}, []
    for ticker, starts in PERIODS.items():
        candles = load(ticker, ASSETS[ticker])
        close = candles["Close"].astype(float)
        returns = close.shift(-1) / close - 1
        prices[ticker] = compute_eight(candles), returns.to_numpy()
        vote = compute_vote(candles).loc[starts[0]:].iloc[:-1]
        votes.append(pd.DataFrame({
            "ticker": ticker, "model": "vote", "seed": 0, "date": vote.index.strftime("%Y-%m-%d"),
            "period": np.searchsorted(pd.to_datetime(starts), vote.index, side="right") - 1,
            "oscillator": vote.to_numpy(), "next_return": returns[vote.index].to_numpy(),
        }))
    jobs = [(t, k, p, s) for p in reversed(range(8)) for t in PERIODS for s in SEEDS for k in NETWORKS]
    results = votes + run_jobs(run_one, jobs, workers, _init_worker, (prices,))
    return pd.concat(results).sort_values(["ticker", "model", "seed", "date"], ignore_index=True)


# ── Trading ───────────────────────────────────


def trade(oscillator: np.ndarray, level: float = BUY) -> np.ndarray:
    """1 after a buy and -1 after a sell, until the opposite signal.  Starts at 0."""
    signal = np.where(oscillator > level, 1.0, np.where(oscillator < -level, -1.0, np.nan))
    return pd.Series(signal).ffill().fillna(0.0).to_numpy()


def each_trade(position: np.ndarray, profit: np.ndarray) -> np.ndarray:
    """Total return of every trade, after costs.  The last may still be open."""
    number = np.cumsum(np.diff(position, prepend=0) != 0)
    table = pd.Series(1 + profit).groupby(number).prod() - 1
    held = pd.Series(position).groupby(number).first() != 0
    return table[held].to_numpy()


def trading_results(position: np.ndarray, returns: np.ndarray, year: int) -> dict:
    profit = daily_profit(position, returns)
    trades = each_trade(position, profit)
    return {**yearly_figures(profit, year), "trades": len(trades),
            "winning_%": (trades > 0).mean() * 100 if len(trades) else 0.0}


def summarise(results: pd.DataFrame, ticker: str) -> dict:
    from rules_verdict import chance_of_luck

    rows = results[results["ticker"] == ticker]
    average = rows.pivot_table(index="date", columns="model", values="oscillator")[MODELS]
    by_day = rows.drop_duplicates("date").set_index("date").loc[average.index]
    returns, period = by_day["next_return"].to_numpy(), by_day["period"].to_numpy()
    year = year_length(pd.to_datetime(average.index))
    both = average.apply(lambda o: pd.Series(trade(o.to_numpy()), index=o.index))
    ways = {"both ways": both, "long only": both.clip(lower=0)}

    table, per_period, gaps = {}, {}, {}
    for way, positions in ways.items():
        for model in MODELS:
            p = positions[model].to_numpy()
            profit = daily_profit(p, returns)
            table[f"{model}, {way}"] = trading_results(p, returns, year)
            per_period[f"{model}, {way}"] = pd.Series(1 + profit).groupby(period).prod() * 100 - 100
            gaps[f"{model}, {way}"] = interval((np.log1p(profit) - np.log1p(returns))[None, :] * 100)
    table["hold"] = trading_results(np.ones(len(returns)), returns, year)
    per_period["hold"] = pd.Series(1 + returns).groupby(period).prod() * 100 - 100
    alone = rows[rows["model"] == "biquaternion"].pivot(index="date", columns="seed", values="oscillator")
    luck = chance_of_luck(both.to_numpy(), returns).set_index(pd.Index(MODELS))
    return {
        "table": pd.DataFrame(table).T, "periods": pd.DataFrame(per_period),
        "luck": luck[["return_alone", "return_of_all"]], "gaps": gaps,
        "one_network": [trading_results(trade(alone[s].to_numpy()), returns, year)["yearly_return"] for s in alone],
        "timing_real": bool(luck.loc["biquaternion", "return_of_all"] < 0.05),
        "beats_holding": {way: gaps[f"biquaternion, {way}"][0] > 0 for way in ways},
    }


def print_summary(results: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    for ticker, starts in PERIODS.items():
        s = summarise(results, ticker)
        print(f"\n=== {ticker} from {starts[0]}, after costs ===")
        print(s["table"].round(2).to_string())
        print("\nprofit per period, %:")
        print(s["periods"][["biquaternion, both ways", "biquaternion, long only", "vote, both ways", "hold"]]
              .rename(index=lambda p: starts[p][:4]).round(1).to_string())
        print("\nhow often luck does as well (alone, and as the best of four):")
        print(s["luck"].round(3).to_string())
        print("each biquaternion network alone, both ways, % a year:", np.round(s["one_network"], 1).tolist())
        for name, (low, high) in s["gaps"].items():
            if name.startswith("biquaternion"):
                print(f"{name}, minus holding, % a day: 95% {low:+.3f} to {high:+.3f}")
        print("VERDICT: the timing is", "real" if s["timing_real"] else "not shown to be better than luck")
        for way, better in s["beats_holding"].items():
            print(f"VERDICT, {way}:", "beats holding" if better else "not shown to beat holding")


# ── Live, for the app ─────────────────────────


def live_oscillator(candles: pd.DataFrame, ticker: str) -> pd.Series:
    """The average oscillator from the first test day to the newest candle.

    Tested days come from the saved results.  Later days use the networks of the
    last test period, which never saw them.
    """
    if ticker not in PERIODS:
        raise ValueError(f"This oscillator was only trained for {' and '.join(PERIODS)}.")
    if not os.path.exists(RESULTS_PATH):
        raise ValueError("This oscillator isn't trained yet. Run: python rules_oscillator.py")
    saved = pd.read_csv(RESULTS_PATH)
    saved = saved[(saved["ticker"] == ticker) & (saved["model"] == "biquaternion")]
    tested = saved.groupby("date")["oscillator"].mean()
    tested.index = pd.to_datetime(tested.index)
    rows = np.flatnonzero(candles.index > tested.index[-1])
    if not len(rows):
        return tested
    inputs, members = compute_eight(candles), []
    for seed in SEEDS:
        model = build_model("biquaternion")
        model.load_weights(os.path.join(LIVE_FOLDER, f"{ticker}_{seed}.weights.h5"))
        with open(os.path.join(LIVE_FOLDER, f"{ticker}_{seed}.json")) as f:
            members.append(oscillate(model, json.load(f), inputs, rows))
    return pd.concat([tested, pd.Series(np.mean(members, axis=0), index=candles.index[rows])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=6, help="networks trained at once")
    args = parser.parse_args()
    if args.summary:
        results = pd.read_csv(RESULTS_PATH)
    else:
        results = run_all(args.workers)
        results.to_csv(RESULTS_PATH, index=False)
    print_summary(results)


if __name__ == "__main__":
    main()
