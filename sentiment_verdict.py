"""
Does news sentiment improve the price forecasts?

Trains the LSTM and Extended MTL three ways, on six test periods and five seeds:

    none      without sentiment
    news      with the daily sentiment features
    shuffled  with the same features on the wrong days, so a gain here can't
              come from the news

Each test period is about six months and is predicted by models trained only on
the days before it.  Fixed in advance: sentiment passes for a model only if its
daily error is lower than both the same model without sentiment and "copy
today's close", with 95% intervals that exclude zero.

    python sentiment_verdict.py             # train everything, then summarise
    python sentiment_verdict.py --summary   # summarise the saved results
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

import config

RESULTS_PATH = os.path.join(config.DATA_CACHE_DIR, "sentiment_verdict.csv")
PERIOD_STARTS = ["2022-02-01", "2022-08-01", "2023-02-01", "2023-08-01", "2024-02-01", "2024-08-01"]
END = "2025-02-01"
MODELS = ["lstm", "extended_mtl"]
ARMS = ["none", "news", "shuffled"]
SEEDS = [1, 2, 3, 4, 5]
EPOCHS = 25
BLOCK_DAYS = 20

_candles = _sentiment = None  # Set in each worker.


def _init_worker(candles, sentiment):
    global _candles, _sentiment
    _candles, _sentiment = candles, sentiment


def split_for(rows: int, test_start: int, first_target: int) -> float:
    """``train_split`` that makes the first test sample predict row ``test_start``."""
    # The half keeps int() from rounding down to the sample before.
    return (test_start - first_target + 0.5) / (rows - first_target)


def run_one(model: str, arm: str, period: int, seed: int) -> pd.DataFrame:
    """Train one model and predict every day of one test period."""
    import tensorflow as tf
    from extended_encoder import prepare_extended_training_data
    from model_analysis import simulate_teacher_forcing
    from model_factory import build_primary_model
    from quaternion_encoder import prepare_training_data

    bounds = PERIOD_STARTS + [str((pd.Timestamp(END) + pd.Timedelta(days=1)).date())]
    candles = _candles[_candles.index < bounds[period + 1]]
    start = int((candles.index < bounds[period]).sum())
    extra = None
    if arm != "none":
        extra = _sentiment.loc[candles.index]
    if arm == "shuffled":
        order = np.random.default_rng(seed).permutation(len(extra))
        extra = pd.DataFrame(extra.to_numpy()[order], index=extra.index, columns=extra.columns)

    seq = config.SEQUENCE_LENGTH
    if model == "extended_mtl":
        data = prepare_extended_training_data(
            candles, sequence_length=seq, train_split=split_for(len(candles), start, seq),
            extra_context=extra,
        )
        X_train = data["X_train"]
    else:
        data = prepare_training_data(
            candles, sequence_length=seq, train_split=split_for(len(candles), start, seq + 1),
            dual_stream=True, volume_ma_window=config.VOLUME_MA_WINDOW, extra_context=extra,
        )
        X_train = [data["X_train"], data["ctx_X_train"]]
    rows = data["test_target_rows"]
    assert rows[0] == start and rows[-1] == len(candles) - 1

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    predictor = build_primary_model(model, sentiment=arm != "none")
    predictor.train(
        X_train, data["y_train"], epochs=EPOCHS, batch_size=config.BATCH_SIZE,
        validation_split=config.VALIDATION_SPLIT, save_best=False,
    )
    predicted = simulate_teacher_forcing(
        predictor, data["scaler"], data["X_test"],
        ctx_X_test=data.get("ctx_X_test"), q_current=data.get("q_current_test"),
    )
    close = candles["Close"].to_numpy(dtype=float)
    return pd.DataFrame({
        "model": model, "arm": arm, "period": period, "seed": seed,
        "date": candles.index[rows].strftime("%Y-%m-%d"),
        "today": close[rows - 1], "actual": close[rows], "predicted": predicted,
    })


def run_all(workers: int) -> pd.DataFrame:
    """Train every combination, using several processes."""
    from data_fetcher import fetch_bitcoin_data, get_ohlcv
    from sentiment_features import news_candles

    # Same ticker twice: another asset's prices must never stand in.
    prices = get_ohlcv(fetch_bitcoin_data(
        ticker_primary=config.NEWS_TICKER, ticker_fallback=config.NEWS_TICKER,
        start=config.DEFAULT_START_DATE,
    ))
    candles, sentiment = news_candles(prices.loc[:END])
    jobs = [(m, a, p, s) for m in MODELS for p in range(len(PERIOD_STARTS)) for s in SEEDS for a in ARMS]
    os.environ["TF_NUM_INTRAOP_THREADS"] = os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    results = []
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(candles, sentiment)) as pool:
        for done in as_completed([pool.submit(run_one, *job) for job in jobs]):
            results.append(done.result())
            if len(results) % 20 == 0:
                print(f"DONE {len(results)} of {len(jobs)}", flush=True)
    return pd.concat(results).sort_values(["model", "arm", "period", "seed", "date"], ignore_index=True)


def interval(daily: np.ndarray, draws: int = 5000) -> tuple[float, float]:
    """95% interval of the mean, resampling blocks because nearby days are alike."""
    rng = np.random.default_rng(0)
    n = len(daily)
    starts = rng.integers(0, n, (draws, int(np.ceil(n / BLOCK_DAYS))))
    rows = (starts[..., None] + np.arange(BLOCK_DAYS)).reshape(draws, -1)[:, :n] % n
    low, high = np.percentile(daily[rows].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def summarise(results: pd.DataFrame) -> dict:
    """Errors per period, the paired comparisons, and the verdict per model."""
    df = results.copy()
    df["error"] = (df["predicted"] / df["actual"] - 1).abs() * 100
    df["copy"] = (df["today"] / df["actual"] - 1).abs() * 100
    df["right_way"] = np.sign(df["predicted"] - df["today"]) == np.sign(df["actual"] - df["today"])
    out = {}
    for model, rows in df.groupby("model", sort=False):
        table = rows.pivot_table(index="period", columns="arm", values="error")
        table["copy"] = rows.groupby("period")["copy"].mean()
        # One value per day: the average error of the five seeds.
        daily = rows.pivot_table(index="date", columns="arm", values="error")
        daily["copy"] = rows.groupby("date")["copy"].first()
        gaps = {}
        for other in ("none", "shuffled", "copy"):
            gap = (daily["news"] - daily[other]).to_numpy()
            per_seed = rows[rows["arm"].isin(["news", other])].pivot_table(
                index=["period", "seed"], columns="arm", values="error")
            gaps[other] = {
                "mean": float(gap.mean()), "interval": interval(gap),
                "periods_better": int((table["news"] < table[other]).sum()),
                "runs_better": int((per_seed["news"] < per_seed[other]).sum()) if other != "copy" else None,
            }
        out[model] = {
            "errors": table, "average": daily.mean(), "gaps": gaps,
            "right_way": rows.groupby("arm")["right_way"].mean() * 100,
            "passes": all(gaps[o]["interval"][1] < 0 for o in ("none", "copy")),
        }
    return out


def print_summary(results: pd.DataFrame) -> None:
    order = ["copy", *ARMS]
    for model, s in summarise(results).items():
        print(f"\n=== {model}: average error, % ===")
        table = s["errors"].rename(index=lambda p: f"from {PERIOD_STARTS[p]}")[order]
        table.loc["all days"] = s["average"][order]
        print(table.round(3).to_string())
        print("called the direction right, %:", s["right_way"][ARMS].round(1).to_dict())
        for other, g in s["gaps"].items():
            low, high = g["interval"]
            print(f"news minus {other}: {g['mean']:+.3f} (95% {low:+.3f} to {high:+.3f}), "
                  f"better in {g['periods_better']} of {len(s['errors'])} periods"
                  + (f", {g['runs_better']} of {len(s['errors']) * results['seed'].nunique()} runs"
                     if g["runs_better"] is not None else ""))
        print("VERDICT:", "sentiment passes" if s["passes"] else "sentiment does not pass")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("--summary", action="store_true", help="only summarise the saved results")
    parser.add_argument("--workers", type=int, default=8, help="models trained at once")
    args = parser.parse_args()
    if args.summary:
        results = pd.read_csv(RESULTS_PATH)
    else:
        results = run_all(args.workers)
        results.to_csv(RESULTS_PATH, index=False)
    print_summary(results)


if __name__ == "__main__":
    main()
