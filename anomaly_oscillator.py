"""
A buy and sell oscillator driven by anomalies in the price.

It follows the four-stage framework of Cansev and Canbolat (2026), "Cognitive
Machine Learning for Operational Technology (OT) Security", IEEE Access,
doi 10.1109/ACCESS.2026.3720760, which looks for attacks in network traffic:

    sensibility    14 scale-free values per day, scaled with training days only
    imagination    a denoising autoencoder that has only ever seen normal days;
                   what it can't redraw is an anomaly
    understanding  a stacked LSTM over the autoencoder's inner values, 10 days
    reason         both scores combined, with weights picked on validation days

What had to change, because markets have no labelled attacks:

    normal days    no unusual move, range or volume (``is_abnormal``)
    label          not "attack" but "does the price do better than usual over the
                   next five days?", so the LSTM's score has a direction
    fusion         direction * (1 - a + a * anomaly), so an anomaly makes the
                   signal stronger.  With a = 1 a normal day gives no signal
    picking a      by Sharpe ratio after costs, not by F1
    inner values   8 instead of 32: with 14 inputs, 32 could copy anything

Anomalies are rare, so one model learns from seven coins together and another
from six funds.  Normal and abnormal days get the same total weight in training,
as the two classes do in the paper.

A signal above ``BUY`` buys and one below ``-BUY`` sells.  The trade is closed
five days after the last signal, because that is as far as the model looks.

Fixed in advance, for comparison:

    lstm   the same without the anomaly score (a = 0)
    raw    an LSTM on the 14 values themselves, without the autoencoder
    fade   no training of a direction: buy after an abnormal drop, sell after an
           abnormal rise
    hold   buying once and holding

The timing is real only if fewer than 5% of slides do as well, counting the best
of the four.  It beats holding only if the 95% interval of the daily difference,
after costs, is above zero.

    python anomaly_oscillator.py             # train everything, then summarise
    python anomaly_oscillator.py --summary   # summarise the saved results
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

import config
from indicators import compute_indicators
from progress import track
from range_verdict import interval, run_jobs
from rules_oscillator import trading_results
from trading_rules import WIPED_OUT, daily_profit, year_length, yearly_figures

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "anomaly_oscillator.csv")
FUSION_PATH = os.path.join(config.DATA_CACHE_DIR, "anomaly_fusion.csv")
LIVE_FOLDER = os.path.join(config.MODEL_SAVE_DIR, "anomaly_oscillator")
GROUPS = {
    "coins": ["BTC-USD", "ETH-USD", "LTC-USD", "XRP-USD", "BNB-USD", "ADA-USD", "DOGE-USD"],
    "funds": ["SPY", "QQQ", "IWM", "EFA", "EEM", "EWJ"],
}
PERIODS = {
    "coins": [f"{year}-01-01" for year in range(2019, 2027)],
    "funds": [f"{year}-01-01" for year in range(2003, 2027, 3)],
}
FIRST_DAY = "1990-01-01"
MODELS = ["fusion", "lstm", "raw", "fade"]
SEEDS = [1, 2, 3, 4]
HORIZON = 5
BUY = 0.3
USUAL = 60            # Days that say what is usual.
ABNORMAL_MOVE = 2.0   # Times the usual spread of daily moves.
ABNORMAL_SIZE = 2.0   # Times the usual range or volume.
FADE_FROM = 0.9       # "fade" trades the most anomalous tenth of days.

# From the paper's tables 2 and 4, except INNER and LSTM_BATCH (it has 100,000
# samples, so a batch of 512 would leave only a few steps per epoch here).
SEQUENCE_LENGTH = 10
INNER = 8
NOISE = 0.1
LSTM_UNITS = (24, 12)
LSTM_DROPOUT = (0.5, 0.4)
LSTM_L2 = 3e-3
DAE_BATCH, DAE_RATE, DAE_PATIENCE = 256, 1e-3, 7
LSTM_BATCH, LSTM_RATE, LSTM_PATIENCE = 128, 5e-4, 5
MAX_EPOCHS = 100
VALIDATION = 0.15
LIMIT = 10.0  # Scaled values are cut off here.

WEIGHTS = np.linspace(0, 1, 11)
LEVELS = np.round(np.arange(0.1, 0.85, 0.1), 1)

_data = None  # Set in each worker: ticker -> Asset data from prepare().


def _init_worker(data):
    global _data
    _data = data


def group_of(ticker: str) -> str:
    for group, tickers in GROUPS.items():
        if ticker in tickers:
            return group
    raise ValueError(f"This oscillator was only trained for {', '.join(sum(GROUPS.values(), []))}.")


# ── Sensibility: inputs ───────────────────────


def compute_features(candles: pd.DataFrame) -> pd.DataFrame:
    """14 values per day that mean the same for any asset, known at that day's close."""
    open_, high, low, close, volume = (candles[c].astype(float) for c in ("Open", "High", "Low", "Close", "Volume"))
    log = np.log(close)
    change = log.diff()
    spread = usual_spread(candles)
    top, bottom = np.maximum(open_, close), np.minimum(open_, close)
    size, volume = np.log(high / low), volume.where(volume > 0)
    size = size.where(size > 0, 1e-9)  # A day without any movement.
    average, wide = close.rolling(20).mean(), close.rolling(20).std()
    table = pd.DataFrame({
        "move": change / spread,
        "gap": np.log(open_ / close.shift(1)) / spread,
        "body": np.log(close / open_) / spread,
        "upper_wick": np.log(high / top) / spread,
        "lower_wick": np.log(bottom / low) / spread,
        "range": np.log(size / size.rolling(USUAL).mean().shift(1)),
        "volume": np.log(volume / volume.rolling(USUAL, min_periods=USUAL // 2).mean().shift(1)),
        "jumpiness": np.log(change.rolling(5).std() / spread),
        "week": log.diff(5) / (spread * 5 ** 0.5),
        "month": log.diff(21) / (spread * 21 ** 0.5),
        "rsi": compute_indicators(candles)["rsi"] / 100,
        "bollinger": (close - average) / (2 * wide),
        "below_high": np.log(close / high.rolling(USUAL).max()) / (spread * USUAL ** 0.5),
        "trend": np.log(close / close.rolling(50).mean()) / (spread * 50 ** 0.5),
    })
    return table.replace([np.inf, -np.inf], np.nan)


def usual_spread(candles: pd.DataFrame) -> pd.Series:
    """The usual size of a daily move, from the days before each day."""
    return np.log(candles["Close"].astype(float)).diff().rolling(USUAL).std().shift(1).replace(0, np.nan)


def is_abnormal(features: pd.DataFrame) -> pd.Series:
    """Days with an unusual move, range or volume, compared with the 60 before."""
    return ((features["move"].abs() > ABNORMAL_MOVE) | (features["range"] > np.log(ABNORMAL_SIZE))
            | (features["volume"] > np.log(ABNORMAL_SIZE)))


def prepare(candles: pd.DataFrame) -> dict:
    """Everything the training and the test need for one asset."""
    features, close = compute_features(candles), candles["Close"].astype(float)
    spread = usual_spread(candles)
    return {
        "days": candles.index,
        "x": features.to_numpy(dtype=float),
        "abnormal": is_abnormal(features).to_numpy(),
        "first": int(np.isfinite(spread.to_numpy()).argmax()) + SEQUENCE_LENGTH,
        # In usual moves, so that calm and wild assets count alike.
        "ahead": (np.log(close.shift(-HORIZON) / close) / spread).to_numpy(),
        "next_return": (close.shift(-1) / close - 1).to_numpy(),
    }


def clean(x: np.ndarray, scaling: dict) -> np.ndarray:
    """Fill gaps and scale, with training figures only."""
    x = np.where(np.isfinite(x), x, scaling["median"])
    return np.clip((x - scaling["mean"]) / (np.asarray(scaling["std"]) + 1e-8), -LIMIT, LIMIT).astype("float32")


def windows(values: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """The 10 days up to and including each row."""
    return values[rows[:, None] + np.arange(1 - SEQUENCE_LENGTH, 1)]


# ── Imagination and understanding: networks ───


def build_autoencoder(inputs: int):
    """The denoising autoencoder, and its first half."""
    import tensorflow as tf

    layers = tf.keras.layers
    wide, middle = max(64, inputs), max(32, inputs // 2)
    start = layers.Input((inputs,))
    x = layers.GaussianNoise(NOISE)(start)  # Only while training.
    for units in (wide, middle):
        x = layers.BatchNormalization()(layers.Dense(units, activation="elu")(x))
    inner = layers.Dense(INNER, activation="elu")(x)
    x = inner
    for units in (middle, wide):
        x = layers.BatchNormalization()(layers.Dense(units, activation="elu")(x))
    return tf.keras.Model(start, layers.Dense(inputs)(x)), tf.keras.Model(start, inner)


def build_lstm(inputs: int):
    """The stacked LSTM.  Its output is before the sigmoid."""
    import tensorflow as tf

    layers, l2 = tf.keras.layers, tf.keras.regularizers.l2
    return tf.keras.Sequential([
        layers.Input((SEQUENCE_LENGTH, inputs)),
        layers.GaussianNoise(NOISE),
        layers.LSTM(LSTM_UNITS[0], return_sequences=True, unroll=True, kernel_regularizer=l2(LSTM_L2)),
        layers.Dropout(LSTM_DROPOUT[0]),
        layers.LSTM(LSTM_UNITS[1], unroll=True, kernel_regularizer=l2(LSTM_L2)),
        layers.Dropout(LSTM_DROPOUT[1]),
        layers.Dense(12, activation="relu"),
        layers.Dense(1),
    ])


def _fit(model, loss, rate, patience, batch, train, validation) -> None:
    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4),
        tf.keras.callbacks.EarlyStopping(patience=patience, restore_best_weights=True),
    ]
    model.compile(optimizer=tf.keras.optimizers.Adam(rate), loss=loss, jit_compile=False)
    model.fit(*train[:2], sample_weight=train[2] if len(train) > 2 else None, validation_data=validation,
              epochs=MAX_EPOCHS, batch_size=batch, callbacks=callbacks, verbose=0)


def _predict(model, x: np.ndarray) -> np.ndarray:
    return model.predict(x, batch_size=4096, verbose=0).astype(float)


def balance(abnormal: np.ndarray) -> np.ndarray:
    """Weights that give normal and abnormal days the same total."""
    share = np.clip(abnormal.mean(), 0.01, 0.99)
    return np.where(abnormal, 0.5 / share, 0.5 / (1 - share))


def split_rows(data: dict, start: pd.Timestamp) -> dict:
    """Training and validation rows of every asset before *start*.

    The outcome of a row must be known before the next part begins.
    """
    pooled = np.sort(np.concatenate([d["days"][d["first"]:d["days"].searchsorted(start)] for d in data.values()]))
    cut = pd.Timestamp(pooled[int(len(pooled) * (1 - VALIDATION))])
    rows = {}
    for ticker, d in data.items():
        a, b = d["days"].searchsorted(cut), d["days"].searchsorted(start)
        rows[ticker] = {"train": np.arange(d["first"], max(a - HORIZON, d["first"])),
                        "validation": np.arange(max(a, d["first"]), max(b - HORIZON, a, d["first"]))}
    return rows


def train(data: dict, start: pd.Timestamp, seed: int) -> tuple[dict, dict, dict]:
    """Train on days before *start*.  Returns the networks, their scaling and the rows."""
    import tensorflow as tf

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    rows = split_rows(data, start)

    def gather(part, value):
        return np.concatenate([value(d)[rows[t][part]] for t, d in data.items()])

    raw = gather("train", lambda d: d["x"])
    scaling = {"median": np.nanmedian(raw, axis=0)}
    filled = np.where(np.isfinite(raw), raw, scaling["median"])
    scaling.update(mean=filled.mean(axis=0), std=filled.std(axis=0))
    x = {t: clean(d["x"], scaling) for t, d in data.items()}
    abnormal = {part: gather(part, lambda d: d["abnormal"]) for part in ("train", "validation")}
    # Better than usual, not "up": otherwise it would learn to buy and never sell.
    usual = np.median(gather("train", lambda d: d["ahead"]))
    label = {part: (gather(part, lambda d: d["ahead"]) > usual).astype("float32")[:, None]
             for part in ("train", "validation")}

    days = {part: np.concatenate([x[t][rows[t][part]] for t in data])[~abnormal[part]] for part in abnormal}
    autoencoder, encoder = build_autoencoder(raw.shape[1])
    _fit(autoencoder, "mae", DAE_RATE, DAE_PATIENCE, DAE_BATCH,
         (days["train"], days["train"]), (days["validation"], days["validation"]))

    networks = {"autoencoder": autoencoder, "encoder": encoder}
    errors = np.concatenate([redraw_error(autoencoder, x[t][rows[t]["validation"]]) for t in data])
    # Share of validation days that were less anomalous.  The paper scales between
    # the lowest and highest, but one crash would squash every other day to zero.
    scaling["errors"] = np.quantile(errors, np.linspace(0, 1, 201))
    for kind in ("lstm", "raw"):
        values = {t: _predict(encoder, x[t]).astype("float32") if kind == "lstm" else x[t] for t in data}
        sets = {part: np.concatenate([windows(values[t], rows[t][part]) for t in data]) for part in label}
        model = networks[kind] = build_lstm(values[next(iter(data))].shape[1])
        _fit(model, tf.keras.losses.BinaryCrossentropy(from_logits=True), LSTM_RATE, LSTM_PATIENCE, LSTM_BATCH,
             (sets["train"], label["train"], balance(abnormal["train"])),
             (sets["validation"], label["validation"], balance(abnormal["validation"])))
        score = _predict(model, sets["validation"])[:, 0]
        # Gives every network the same swing, however unsure it is.
        scaling[f"{kind}_middle"], scaling[f"{kind}_swing"] = score.mean(), max(score.std(), 1e-6)
    return networks, {k: np.asarray(v).tolist() for k, v in scaling.items()}, rows


def redraw_error(autoencoder, x: np.ndarray) -> np.ndarray:
    return np.abs(_predict(autoencoder, x) - x).mean(axis=1) if len(x) else np.empty(0)


def judge(networks: dict, scaling: dict, asset: dict, rows: np.ndarray) -> pd.DataFrame:
    """Anomaly score (0 to 1) and directions (-1 to 1) for some days of one asset."""
    x = clean(asset["x"], scaling)
    error = redraw_error(networks["autoencoder"], x[rows])
    out = {"anomaly": np.interp(error, scaling["errors"], np.linspace(0, 1, len(scaling["errors"])))}
    for kind in ("lstm", "raw"):
        if kind in networks:
            values = _predict(networks["encoder"], x).astype("float32") if kind == "lstm" else x
            score = _predict(networks[kind], windows(values, rows))[:, 0]
            out[kind] = np.tanh((score - scaling[f"{kind}_middle"]) / scaling[f"{kind}_swing"])
    return pd.DataFrame(out)


# ── Reason: one signal from both scores ───────


def fuse(direction, anomaly, weight: float):
    return direction * (1 - weight + weight * anomaly)


def to_common_level(signal, level: float):
    """Stretch the signal so that *level* lands on ``BUY``.  It stays within -1 and 1."""
    signal = np.clip(signal, -1 + 1e-9, 1 - 1e-9)
    return np.tanh(np.arctanh(signal) * np.arctanh(BUY) / np.arctanh(level))


def trade(oscillator: np.ndarray, level: float = BUY) -> np.ndarray:
    """1 after a buy and -1 after a sell, until the opposite or ``HORIZON`` days without a signal."""
    signal = np.where(oscillator > level, 1.0, np.where(oscillator < -level, -1.0, np.nan))
    return pd.Series(signal).ffill(limit=HORIZON - 1).fillna(0.0).to_numpy()


def pick_fusion(validation: pd.DataFrame, kind: str, weights=WEIGHTS) -> tuple[float, float]:
    """The weight and level with the best Sharpe ratio after costs on validation days."""
    best, choice = -np.inf, (weights[0], LEVELS[0])
    for weight in weights:
        signal = fuse(validation[kind], validation["anomaly"], weight)
        for level in LEVELS:
            profits = [pd.Series(daily_profit(trade(signal[rows.index].to_numpy(), level), rows["next_return"].to_numpy()),
                                 index=rows["date"]) for _, rows in validation.groupby("ticker")]
            daily = pd.concat(profits, axis=1).mean(axis=1)
            sharpe = daily.mean() / daily.std() if daily.std() else 0.0
            if sharpe > best:
                best, choice = sharpe, (weight, level)
    return float(choice[0]), float(choice[1])


def fade(anomaly, move):
    """Against the day's move, on the most anomalous days only."""
    return np.where(anomaly > FADE_FROM, -np.sign(move), 0.0)


# ── Test ──────────────────────────────────────


def run_one(group: str, period: int, seed: int) -> pd.DataFrame:
    """Train one set of networks and judge its validation and test days."""
    data = {t: _data[t] for t in GROUPS[group] if t in _data}
    starts = [pd.Timestamp(s) for s in PERIODS[group]]
    last = period + 1 == len(starts)
    networks, scaling, rows = train(data, starts[period], 100 * period + seed)
    if last:  # The app carries on with these.
        os.makedirs(LIVE_FOLDER, exist_ok=True)
        for name in ("autoencoder", "lstm"):
            networks[name].save_weights(os.path.join(LIVE_FOLDER, f"{group}_{seed}_{name}.weights.h5"))
        with open(os.path.join(LIVE_FOLDER, f"{group}_{seed}.json"), "w") as f:
            json.dump(scaling, f)
    frames = []
    for ticker, d in data.items():
        a = max(d["days"].searchsorted(starts[period]), d["first"])
        # The final day has no next return yet.
        b = len(d["days"]) - 1 if last else d["days"].searchsorted(starts[period + 1])
        for part, chosen in (("validation", rows[ticker]["validation"]), ("test", np.arange(a, max(a, b)))):
            if len(chosen):
                frames.append(judge(networks, scaling, d, chosen).assign(
                    group=group, period=period, seed=seed, part=part, ticker=ticker, date=d["days"][chosen],
                    abnormal=d["abnormal"][chosen], move=d["x"][chosen, 0],
                    ahead=d["ahead"][chosen], next_return=d["next_return"][chosen]))
    return pd.concat(frames)


def combine(runs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average the seeds, pick the fusion of each period, and give each model's oscillator."""
    keys = ["group", "period", "part", "ticker", "date"]
    average = runs.drop(columns="seed").groupby(keys, as_index=False).mean()
    tested, picks = [], []
    for (group, period), rows in average.groupby(["group", "period"]):
        validation = rows[rows["part"] == "validation"].reset_index(drop=True)
        test = rows[rows["part"] == "test"].copy()
        chosen = {"fusion": ("lstm", WEIGHTS), "lstm": ("lstm", [0.0]), "raw": ("raw", [0.0])}
        directions = {}
        for name, (kind, weights) in chosen.items():
            weight, level = pick_fusion(validation, kind, weights)
            directions[name] = to_common_level(fuse(test[kind], test["anomaly"], weight), level)
            picks.append({"group": group, "period": period, "model": name, "weight": weight, "level": level})
        test["direction"] = test["lstm"]
        tested.append(test.assign(**directions, fade=fade(test["anomaly"], test["move"])))
    columns = ["group", "period", "ticker", "date", "anomaly", "abnormal", "direction", "ahead", "next_return", *MODELS]
    return pd.concat(tested)[columns].sort_values(["ticker", "date"], ignore_index=True), pd.DataFrame(picks)


def run_all(workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    from rules_verdict import load

    tickers = sum(GROUPS.values(), [])
    data = {t: prepare(load(t, FIRST_DAY)) for t in track(tickers, len(tickers), "Downloading")}
    # Latest periods first: they take longest.
    jobs = [(g, p, s) for p in reversed(range(8)) for g in ("funds", "coins") for s in SEEDS]
    return combine(pd.concat(run_jobs(run_one, jobs, workers, _init_worker, (data,)), ignore_index=True))


# ── Summary ───────────────────────────────────


def ranking_skill(score: np.ndarray, better: np.ndarray) -> float:
    """How often a better day was given a higher score than a worse one.  0.5 is chance."""
    ranks, ups = pd.Series(score).rank().to_numpy(), better.sum()
    return float((ranks[better].sum() - ups * (ups + 1) / 2) / (ups * (len(better) - ups)))


def chance_of_luck(positions: dict, returns: np.ndarray, slides: int = 1000) -> pd.DataFrame:
    """How often sliding a model's trades along the prices does as well.

    *positions* holds days x assets for each model.  All assets slide together,
    because they move together.
    """
    n = len(returns)
    offsets = np.concatenate([[0], np.random.default_rng(0).integers(1, n, slides)])
    z = {}
    for model, position in positions.items():
        score = np.array([np.nanmean(np.roll(position, k, axis=0) * returns) for k in offsets])
        z[model] = (score - score[1:].mean()) / max(score[1:].std(), 1e-12)
    z = pd.DataFrame(z)
    return pd.DataFrame({"alone": (z[1:] >= z.iloc[0]).mean(), "of_all": [(z[1:].max(axis=1) >= z[m][0]).mean() for m in z]})


def summarise(results: pd.DataFrame, tickers: list[str], models: list[str] = MODELS) -> dict:
    """Trading results for some assets, held in equal parts.  The verdict is on the first model."""
    rows = results[results["ticker"].isin(tickers)]
    grid = lambda column: rows.pivot(index="date", columns="ticker", values=column).astype(float)
    wide = grid("next_return")
    returns, year = wide.to_numpy(), year_length(pd.to_datetime(wide.index))
    held = {m: grid(m).apply(lambda o: pd.Series(trade(o.to_numpy()), index=o.index)).to_numpy() for m in models}
    holding = np.nanmean(returns, axis=1)
    period = rows.drop_duplicates("date").set_index("date").loc[wide.index, "period"].to_numpy()

    table, daily, periods, gaps = {}, {}, {"hold": pd.Series(1 + holding).groupby(period).prod() * 100 - 100}, {}
    for way, change in (("both ways", lambda p: p), ("long only", lambda p: np.maximum(p, 0))):
        for model in models:
            profits = np.column_stack([
                np.where(np.isnan(r), np.nan, daily_profit(change(p), np.nan_to_num(r)))
                for p, r in zip(held[model].T, returns.T)])
            trades = sum(trading_results(change(p), np.nan_to_num(r), year)["trades"] for p, r in zip(held[model].T, returns.T))
            profit = np.maximum(np.nanmean(profits, axis=1), WIPED_OUT)
            name = f"{model}, {way}"
            daily[name] = np.log1p(profit)
            table[name] = {**yearly_figures(profit, year), "trades": trades,
                           "in_market_%": np.mean(change(held[model]) != 0) * 100}
            periods[name] = pd.Series(1 + profit).groupby(period).prod() * 100 - 100
            gaps[name] = interval((np.log1p(profit) - np.log1p(holding))[None, :] * 100)
    table["hold"] = {**yearly_figures(holding, year), "trades": len(tickers), "in_market_%": 100}

    known = rows[rows["ahead"].notna() & rows["direction"].notna()]
    skill = {}
    for name, days in (("all days", known), ("abnormal days", known[known["abnormal"] > 0.5])):
        better = (days["ahead"] > known["ahead"].median()).to_numpy()
        skill[name] = {"days": len(days), "skill": ranking_skill(days["direction"], better)}
    luck = chance_of_luck(held, returns)
    return {
        "table": pd.DataFrame(table).T, "periods": pd.DataFrame(periods), "luck": luck, "gaps": gaps, "skill": skill, "daily": daily,
        "timing_real": bool(luck.loc[models[0], "of_all"] < 0.05),
        "beats_holding": {way: gaps[f"{models[0]}, {way}"][0] > 0 for way in ("both ways", "long only")},
    }


def print_summary(results: pd.DataFrame, picks: pd.DataFrame) -> None:
    pd.set_option("display.width", 220)
    for group, tickers in GROUPS.items():
        for name, chosen in ((tickers[0], tickers[:1]), (f"all {len(tickers)} {group}, equal parts", tickers)):
            s = summarise(results, chosen)
            print(f"\n=== {name} from {PERIODS[group][0]}, after costs ===")
            print(s["table"].round(2).to_string())
            print("\nprofit per period, %:")
            print(s["periods"][["fusion, both ways", "fusion, long only", "hold"]]
                  .rename(index=lambda p: PERIODS[group][p][:4]).round(1).to_string())
            print("\nhow often luck does as well (alone, and as the best of four):")
            print(s["luck"].round(3).to_string())
            for days, k in s["skill"].items():
                print(f"ranking skill on {k['days']} {days}: {k['skill']:.3f} (0.5 is chance)")
            for way in s["beats_holding"]:
                low, high = s["gaps"][f"fusion, {way}"]
                print(f"fusion, {way}, minus holding, % a day: 95% {low:+.3f} to {high:+.3f}")
            print("VERDICT: the timing is", "real" if s["timing_real"] else "not shown to be better than luck")
            for way, better in s["beats_holding"].items():
                print(f"VERDICT, {way}:", "beats holding" if better else "not shown to beat holding")
    print("\npicked on validation days (weight of the anomaly score, level):")
    print(picks[picks["model"] == "fusion"].pivot(index="period", columns="group", values=["weight", "level"]).to_string())
    btc = results[results["ticker"] == "BTC-USD"].nlargest(8, "anomaly")
    print("\nmost anomalous Bitcoin days:", ", ".join(sorted(str(d)[:10] for d in btc["date"])))


# ── Live, for the app ─────────────────────────


def live_signals(candles: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """``oscillator`` and ``anomaly`` from the first test day to the newest candle.

    Tested days come from the saved results.  Later days use the networks of the
    last test period, which never saw them.
    """
    group = group_of(ticker)
    if not (os.path.exists(RESULTS_PATH) and os.path.exists(FUSION_PATH)):
        raise ValueError("This oscillator isn't trained yet. Run: python anomaly_oscillator.py")
    saved = pd.read_csv(RESULTS_PATH, parse_dates=["date"])
    saved = saved[saved["ticker"] == ticker].set_index("date")
    tested = saved[["fusion", "anomaly"]].rename(columns={"fusion": "oscillator"})
    rows = np.flatnonzero(candles.index > tested.index[-1])
    if not len(rows):
        return tested
    asset, members = prepare(candles), []
    for seed in SEEDS:
        with open(os.path.join(LIVE_FOLDER, f"{group}_{seed}.json")) as f:
            scaling = json.load(f)
        networks = dict(zip(("autoencoder", "encoder"), build_autoencoder(asset["x"].shape[1])), lstm=build_lstm(INNER))
        for name in ("autoencoder", "lstm"):
            networks[name].load_weights(os.path.join(LIVE_FOLDER, f"{group}_{seed}_{name}.weights.h5"))
        members.append(judge(networks, scaling, asset, rows))
    average = sum(members) / len(members)
    picks = pd.read_csv(FUSION_PATH)
    pick = picks[(picks["group"] == group) & (picks["model"] == "fusion")].sort_values("period").iloc[-1]
    signal = to_common_level(fuse(average["lstm"], average["anomaly"], pick["weight"]), pick["level"])
    return pd.concat([tested, pd.DataFrame(
        {"oscillator": signal.to_numpy(), "anomaly": average["anomaly"].to_numpy()}, index=candles.index[rows])])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=12, help="networks trained at once")
    args = parser.parse_args()
    if args.summary:
        results, picks = pd.read_csv(RESULTS_PATH, parse_dates=["date"]), pd.read_csv(FUSION_PATH)
    else:
        results, picks = run_all(args.workers)
        results.to_csv(RESULTS_PATH, index=False)
        picks.to_csv(FUSION_PATH, index=False)
    print_summary(results, picks)


if __name__ == "__main__":
    main()
