"""
FastAPI Web Server for the Quaternion LSTM Price Predictor Dashboard.

Provides REST endpoints for:
  - Running inference and returning prediction data
  - Background training with real-time progress polling
  - Full configuration management (read/write config.py)
  - Model file management (upload, download, list, activate, delete)
  - Yahoo Finance ticker autocomplete
"""

import os
import re
import json
import threading
import time
import logging
import importlib
import shutil
from datetime import date, datetime
from pathlib import Path
from typing import Optional, List

import numpy as np
import pandas as pd
import tensorflow as tf
from fastapi import FastAPI, UploadFile, File, Query, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from pydantic import BaseModel

# Project modules
import anomaly_oscillator
import config
import momentum_sizing
from data_fetcher import fetch_bitcoin_data, get_ohlcv
from quaternion_encoder import (
    encode_dataframe,
    compute_quaternion_path,
    prepare_training_data,
    compute_residuals,
    predict_states,
    stack_train_test,
    prepare_oscillator_data,
)
from extended_encoder import prepare_extended_training_data
from oscillator_data import prepare_oscillator_training_data
from price_bounds import daily_bands
from risk_plan import horizons, likely_range, range_score, risk_plan
from rules_oscillator import BUY, live_oscillator, trade, trading_results
from trading_rules import RULES, compute_lines, compute_positions, daily_profit, year_length, yearly_figures
from model_factory import (
    base_model_name,
    build_primary_model,
    check_model_target,
    uses_sentiment,
    wrap_loaded_model,
)
from sentiment_features import headlines_for_day, news_candles
from signal_model import ResidualOscillator
from model_analysis import (
    simulate_autoregressive,
    simulate_teacher_forcing,
    analyze_errors,
    persistence_baseline,
    skill_score,
)

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Global training state (shared with polling endpoint)
# ──────────────────────────────────────────────
TRAINING_STATE = {
    "is_training": False,
    "phase": "idle",           # idle | primary | oscillator | complete | error
    "epoch": 0,
    "total_epochs": 0,
    "history": {
        "loss": [],
        "val_loss": [],
        "mae": [],
        "val_mae": [],
    },
    "logs": [],
    "progress_log": "",
    "error": None,
}

# Track which models are active
ACTIVE_MODELS = {
    "primary": "best_model.keras",
    "oscillator": "oscillator_model.keras",
}


# ──────────────────────────────────────────────
# Keras Callback for real-time training progress
# ──────────────────────────────────────────────
class TrainingStateCallback(tf.keras.callbacks.Callback):
    """Writes training metrics to TRAINING_STATE for real-time UI polling."""

    def __init__(self, phase: str = "primary"):
        super().__init__()
        self.phase = phase

    def on_train_begin(self, logs=None):
        TRAINING_STATE["phase"] = self.phase
        TRAINING_STATE["is_training"] = True
        TRAINING_STATE["error"] = None
        if self.phase == "primary":
            # Reset history only for primary phase
            TRAINING_STATE["history"] = {
                "loss": [], "val_loss": [], "mae": [], "val_mae": [],
            }
            TRAINING_STATE["logs"] = []

    def on_epoch_begin(self, epoch, logs=None):
        TRAINING_STATE["epoch"] = epoch + 1
        total = self.params.get("epochs", 0)
        TRAINING_STATE["total_epochs"] = total
        TRAINING_STATE["logs"].append(
            f"[{self.phase.upper()}] Epoch {epoch + 1}/{total} starting..."
        )

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        loss = logs.get("loss", 0)
        val_loss = logs.get("val_loss", 0)
        mae = logs.get("mae", 0)
        val_mae = logs.get("val_mae", 0)

        TRAINING_STATE["history"]["loss"].append(round(float(loss), 6))
        TRAINING_STATE["history"]["val_loss"].append(round(float(val_loss), 6))
        TRAINING_STATE["history"]["mae"].append(round(float(mae), 6))
        TRAINING_STATE["history"]["val_mae"].append(round(float(val_mae), 6))

        total = self.params.get("epochs", 0)
        pct = ((epoch + 1) / total * 100) if total > 0 else 0
        bar_len = 30
        filled = int(bar_len * (epoch + 1) / total) if total > 0 else 0
        bar = "█" * filled + "░" * (bar_len - filled)
        TRAINING_STATE["progress_log"] = f"[{bar}] {pct:.0f}%"

        TRAINING_STATE["logs"].append(
            f"[{self.phase.upper()}] Epoch {epoch + 1}/{total} — "
            f"loss: {loss:.6f}, val_loss: {val_loss:.6f}, "
            f"mae: {mae:.6f}, val_mae: {val_mae:.6f}"
        )

    def on_train_end(self, logs=None):
        TRAINING_STATE["logs"].append(
            f"[{self.phase.upper()}] Training complete."
        )


# ──────────────────────────────────────────────
# FastAPI Application
# ──────────────────────────────────────────────
app = FastAPI(title="Quaternion AI Predictor", version="1.0.0")

# Serve static files (React build)
STATIC_DIR = os.path.join(os.path.dirname(__file__), "web", "dist")
if os.path.exists(STATIC_DIR):
    app.mount("/assets", StaticFiles(directory=os.path.join(STATIC_DIR, "assets")), name="assets")

# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

# ── Config Endpoints ──────────────────────────

class ConfigUpdate(BaseModel):
    """Accepts a partial or full config update."""
    # Data source
    ticker_primary: Optional[str] = None
    ticker_fallback: Optional[str] = None
    default_start_date: Optional[str] = None
    default_interval: Optional[str] = None
    # Sequence
    sequence_length: Optional[int] = None
    # Dual-stream
    dual_stream: Optional[bool] = None
    context_lstm_units: Optional[int] = None
    volume_ma_window: Optional[int] = None
    fusion_strategy: Optional[str] = None
    fusion_dense_units: Optional[int] = None
    context_dropout_rate: Optional[float] = None
    # Model architecture
    model_type: Optional[str] = None
    lstm_units: Optional[int] = None
    dense_units: Optional[int] = None
    dropout_rate: Optional[float] = None
    # Training
    learning_rate: Optional[float] = None
    batch_size: Optional[int] = None
    epochs: Optional[int] = None
    validation_split: Optional[float] = None
    train_test_split: Optional[float] = None
    # Oscillator
    oscillator_seq_len: Optional[int] = None
    oscillator_lstm_units: Optional[int] = None
    oscillator_dense_units: Optional[int] = None
    oscillator_epochs: Optional[int] = None
    oscillator_learning_rate: Optional[float] = None
    mean_center_oscillator: Optional[bool] = None
    # Reproducibility
    random_seed: Optional[int] = None


# Map ConfigUpdate field names → config.py variable names
_CONFIG_FIELD_MAP = {
    "ticker_primary": "TICKER_PRIMARY",
    "ticker_fallback": "TICKER_FALLBACK",
    "default_start_date": "DEFAULT_START_DATE",
    "default_interval": "DEFAULT_INTERVAL",
    "sequence_length": "SEQUENCE_LENGTH",
    "dual_stream": "DUAL_STREAM",
    "context_lstm_units": "CONTEXT_LSTM_UNITS",
    "volume_ma_window": "VOLUME_MA_WINDOW",
    "fusion_strategy": "FUSION_STRATEGY",
    "fusion_dense_units": "FUSION_DENSE_UNITS",
    "context_dropout_rate": "CONTEXT_DROPOUT_RATE",
    "model_type": "MODEL_TYPE",
    "lstm_units": "LSTM_UNITS",
    "dense_units": "DENSE_UNITS",
    "dropout_rate": "DROPOUT_RATE",
    "learning_rate": "LEARNING_RATE",
    "batch_size": "BATCH_SIZE",
    "epochs": "EPOCHS",
    "validation_split": "VALIDATION_SPLIT",
    "train_test_split": "TRAIN_TEST_SPLIT",
    "oscillator_seq_len": "OSCILLATOR_SEQ_LEN",
    "oscillator_lstm_units": "OSCILLATOR_LSTM_UNITS",
    "oscillator_dense_units": "OSCILLATOR_DENSE_UNITS",
    "oscillator_epochs": "OSCILLATOR_EPOCHS",
    "oscillator_learning_rate": "OSCILLATOR_LEARNING_RATE",
    "mean_center_oscillator": "MEAN_CENTER_OSCILLATOR",
    "random_seed": "RANDOM_SEED",
}


@app.get("/api/config")
async def get_config():
    """Return all configuration parameters grouped by category."""
    return {
        "data_source": {
            "ticker_primary": config.TICKER_PRIMARY,
            "ticker_fallback": config.TICKER_FALLBACK,
            "default_start_date": config.DEFAULT_START_DATE,
            "default_interval": config.DEFAULT_INTERVAL,
        },
        "sequence": {
            "sequence_length": config.SEQUENCE_LENGTH,
            "n_features": config.N_FEATURES,
        },
        "dual_stream": {
            "dual_stream": config.DUAL_STREAM,
            "n_context_features": config.N_CONTEXT_FEATURES,
            "context_lstm_units": config.CONTEXT_LSTM_UNITS,
            "volume_ma_window": config.VOLUME_MA_WINDOW,
            "fusion_strategy": config.FUSION_STRATEGY,
            "fusion_dense_units": config.FUSION_DENSE_UNITS,
            "context_dropout_rate": config.CONTEXT_DROPOUT_RATE,
        },
        "model_architecture": {
            "model_type": config.MODEL_TYPE,
            "lstm_units": config.LSTM_UNITS,
            "dense_units": config.DENSE_UNITS,
            "dropout_rate": config.DROPOUT_RATE,
        },
        "training": {
            "learning_rate": config.LEARNING_RATE,
            "batch_size": config.BATCH_SIZE,
            "epochs": config.EPOCHS,
            "validation_split": config.VALIDATION_SPLIT,
            "train_test_split": config.TRAIN_TEST_SPLIT,
        },
        "oscillator": {
            "oscillator_seq_len": config.OSCILLATOR_SEQ_LEN,
            "oscillator_lstm_units": config.OSCILLATOR_LSTM_UNITS,
            "oscillator_dense_units": config.OSCILLATOR_DENSE_UNITS,
            "oscillator_epochs": config.OSCILLATOR_EPOCHS,
            "oscillator_learning_rate": config.OSCILLATOR_LEARNING_RATE,
            "mean_center_oscillator": config.MEAN_CENTER_OSCILLATOR,
        },
        "reproducibility": {
            "random_seed": config.RANDOM_SEED,
        },
        "active_models": ACTIVE_MODELS,
    }


@app.post("/api/config")
async def update_config(update: ConfigUpdate):
    """Update config values in-memory and persist to config.py on disk."""
    config_path = os.path.join(os.path.dirname(__file__), "config.py")

    with open(config_path, "r", encoding="utf-8") as f:
        content = f.read()

    updates = update.model_dump(exclude_none=True)
    if not updates:
        return {"status": "no changes"}

    for field_name, value in updates.items():
        config_var = _CONFIG_FIELD_MAP.get(field_name)
        if not config_var:
            continue

        # Update in-memory
        setattr(config, config_var, value)

        # Update on disk — match the variable assignment line
        if isinstance(value, str):
            replacement = f'{config_var}: str = "{value}"'
            pattern = rf'^{config_var}:\s*str\s*=\s*".*?"'
        elif isinstance(value, bool):
            replacement = f"{config_var}: bool = {value}"
            pattern = rf"^{config_var}:\s*bool\s*=\s*(True|False)"
        elif isinstance(value, int):
            replacement = f"{config_var}: int = {value}"
            pattern = rf"^{config_var}:\s*int\s*=\s*\d+"
        elif isinstance(value, float):
            replacement = f"{config_var}: float = {value}"
            pattern = rf"^{config_var}:\s*float\s*=\s*[\d.]+"
        else:
            continue

        content = re.sub(pattern, replacement, content, flags=re.MULTILINE)

    with open(config_path, "w", encoding="utf-8") as f:
        f.write(content)

    return {"status": "ok", "updated": list(updates.keys())}


# ── Ticker Search ─────────────────────────────

@app.get("/api/search")
async def search_ticker(q: str = Query(..., min_length=1)):
    """Yahoo Finance ticker autocomplete."""
    try:
        import yfinance as yf
        search = yf.Search(q, max_results=6)
        quotes = []
        for quote in (search.quotes or []):
            quotes.append({
                "symbol": quote.get("symbol", ""),
                "shortname": quote.get("shortname", quote.get("longname", "")),
                "exchange": quote.get("exchange", ""),
                "type": quote.get("quoteType", ""),
            })
        return {"results": quotes[:5]}
    except Exception as e:
        logger.warning("Ticker search failed: %s", e)
        return {"results": [], "error": str(e)}


# ── Prices ────────────────────────────────────

class UnknownTicker(ValueError):
    """Yahoo Finance has no prices for the requested ticker."""


def _fetch_prices(ticker: Optional[str] = None, start: Optional[str] = None):
    """
    Daily candles for ``ticker``, or for the configured ticker if none is given.

    The configured fallback only stands in for the configured ticker: showing
    another asset's prices under the name the user asked for would mislead.
    """
    try:
        return get_ohlcv(fetch_bitcoin_data(
            ticker_primary=ticker or config.TICKER_PRIMARY,
            ticker_fallback=ticker or config.TICKER_FALLBACK,
            start=start or config.DEFAULT_START_DATE,
            interval=config.DEFAULT_INTERVAL,
        ))
    except ValueError as e:
        if ticker:
            raise UnknownTicker(f"No price history found for {ticker}.") from e
        raise


def _news_window(ohlcv_df, ticker: Optional[str] = None):
    """The candles a sentiment model may use, and their sentiment features."""
    symbol = ticker or config.TICKER_PRIMARY
    if symbol != config.NEWS_TICKER:
        raise ValueError(f"Sentiment models use Bitcoin news, so they can't be used on {symbol}.")
    return news_candles(ohlcv_df)


def _price_bands(candles, index) -> Optional[dict]:
    """
    Each charted day's expected high and low, forecast the day before, and the
    days with a pattern worth a marker.  None without about two years of history.
    """
    if config.DEFAULT_INTERVAL != "1d":
        return None
    bands = daily_bands(candles).reindex(index)
    if bands["band_high"].isna().all():
        return None
    # A marker depends on the close, so an unfinished day can't have one yet.
    finished = index < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    return {
        **{side: [None if pd.isna(v) else round(float(v), 4) for v in bands[f"band_{side}"]]
           for side in ("high", "low")},
        "above": np.flatnonzero((bands["strong"] == True) & finished).tolist(),  # noqa: E712 (may be NaN)
        "below": np.flatnonzero((bands["weak"] == True) & finished).tolist(),  # noqa: E712
    }


def _prepare(ohlcv_df, arch_type: str, seq_len: int, dual_stream: bool, sentiment=None):
    """Model inputs and targets for one architecture."""
    if arch_type == "extended_mtl":
        return prepare_extended_training_data(
            ohlcv_df,
            sequence_length=seq_len,
            train_split=config.TRAIN_TEST_SPLIT,
            extra_context=sentiment,
        )
    return prepare_training_data(
        ohlcv_df,
        sequence_length=seq_len,
        train_split=config.TRAIN_TEST_SPLIT,
        use_path_deltas=False,
        dual_stream=dual_stream,
        volume_ma_window=config.VOLUME_MA_WINDOW if config.DUAL_STREAM else 20,
        extra_context=sentiment,
    )


# ── Inference / Data Endpoint ─────────────────

@app.get("/api/data")
async def get_prediction_data(
    models: List[str] = Query(default=[]),
    oscillator: Optional[str] = Query(default=None),
    ticker: Optional[str] = Query(default=None)
):
    """Run full inference pipeline and return prediction data for charts."""
    try:
        # 1. Fetch OHLCV data
        ohlcv_df = _fetch_prices(ticker)
        candles = ohlcv_df  # Full history, even if the chart ends with the news.

        if not models:
            models = [ACTIVE_MODELS["primary"]]

        import tensorflow as tf
        from lstm_model import ContextDropout
        
        loaded_models = []
        skipped_models = []
        
        # Phase 1: Load all models and determine sequence lengths
        for model_filename in models:
            model_path = os.path.join(config.MODEL_SAVE_DIR, model_filename)
            if not os.path.exists(model_path):
                logger.warning("Requested model not found: %s", model_filename)
                continue
                
            temp_model = tf.keras.models.load_model(
                model_path,
                custom_objects={"ContextDropout": ContextDropout}
            )
            
            try:
                predictor, mod_type, dual_stream = wrap_loaded_model(temp_model, model_filename)
            except ValueError as e:
                logger.warning("%s", e)
                skipped_models.append({"name": model_filename, "reason": str(e)})
                continue

            # Safely infer expected sequence length from model inputs
            seq_len = config.SEQUENCE_LENGTH
            try:
                # e.g., shape is (None, 60, 4)
                input_shape = temp_model.inputs[0].shape
                if len(input_shape) >= 2 and input_shape[1] is not None:
                    seq_len = int(input_shape[1])
            except Exception as e:
                logger.warning("Could not infer sequence length for %s: %s", model_filename, e)
                
            loaded_models.append({
                "filename": model_filename,
                "predictor": predictor,
                "seq_len": seq_len,
                "mod_type": mod_type,
                "dual_stream": dual_stream,
                "sentiment": uses_sentiment(temp_model),
            })
            
        if not loaded_models and skipped_models:
            return JSONResponse(
                status_code=409,
                content={"error": " ".join(m["reason"] for m in skipped_models)},
            )
        if not loaded_models:
            return JSONResponse(status_code=404, content={"error": "No valid models found to load."})

        # Sentiment models are tested where the news ends, other models on the
        # newest prices.  The first model decides which period is shown: on the
        # other period, a model would be judged on days it was trained on.
        sentiment = None
        news_end = None
        with_news = loaded_models[0]["sentiment"]
        for m in loaded_models:
            if m["sentiment"] != with_news:
                skipped_models.append({
                    "name": m["filename"],
                    "reason": "Tested on a different period, so it can't share a chart with "
                              f"{loaded_models[0]['filename'].removesuffix('.keras')}.",
                })
        loaded_models = [m for m in loaded_models if m["sentiment"] == with_news]
        if with_news:
            try:
                ohlcv_df, sentiment = _news_window(ohlcv_df, ticker)
            except ValueError as e:
                return JSONResponse(status_code=409, content={"error": str(e)})
            news_end = ohlcv_df.index[-1].strftime("%Y-%m-%d")

        close = ohlcv_df["Close"].to_numpy(dtype=float)
        model_runs = []

        # Phase 2: Run inference individually with the correct sequence lengths
        for m_info in loaded_models:
            model_filename = m_info["filename"]
            predictor = m_info["predictor"]
            seq_len = m_info["seq_len"]
            m_mod_type = m_info.get("mod_type", "lstm")
            
            m_data = _prepare(ohlcv_df, m_mod_type, seq_len, m_info["dual_stream"], sentiment)
            
            predicted_prices = simulate_teacher_forcing(
                predictor,
                m_data["scaler"],
                m_data["X_test"],
                ctx_X_test=m_data.get("ctx_X_test"),
                q_current=m_data.get("q_current_test"),
            )
            model_runs.append((model_filename, m_data["test_target_rows"], predicted_prices))

            if len(model_runs) == 1:
                primary_predictor = predictor
                primary_mod_type = m_mod_type
                data = m_data  # Save for oscillator

        # Phase 3: Compare every model with real closes and the baseline.
        # Each test set ends on the newest row, so shorter ones pad on the left.
        chart_rows = max((rows for _, rows, _ in model_runs), key=len)
        actual_prices = close[chart_rows]
        baseline_prices = persistence_baseline(close, chart_rows)

        def _metrics(actual, predicted):
            return {k: round(float(v), 4) for k, v in analyze_errors(actual, predicted).items()}

        model_predictions = []
        for model_filename, rows, predicted_prices in model_runs:
            padding = [None] * (len(chart_rows) - len(rows))
            model_predictions.append({
                "name": model_filename,
                "predicted_prices": padding + [round(float(p), 4) for p in predicted_prices],
                "metrics": _metrics(close[rows], predicted_prices),
                # > 0 beats copying today's close, < 0 is worse
                "skill_vs_baseline": round(
                    skill_score(close[rows], predicted_prices, persistence_baseline(close, rows)), 4
                ),
            })

        # 7. Oscillator signals (using the first loaded model's residuals)
        signals = []
        next_signal = 0.0
        oscillator_error = None
        if model_runs:
            osc_name = oscillator if oscillator else ACTIVE_MODELS.get("oscillator", "")
            osc_path = os.path.join(config.MODEL_SAVE_DIR, osc_name)
            if os.path.exists(osc_path):
                try:
                    residuals, pred_q = compute_residuals(
                        primary_predictor, scaler=data["scaler"], **stack_train_test(data)
                    )
    
                    temp_osc = tf.keras.models.load_model(osc_path, compile=False)
                    check_model_target(temp_osc, osc_name)
                    osc_type_name = base_model_name(temp_osc)

                    # Determine internal type string based on model name
                    if osc_type_name == "ClassificationOscillator":
                        internal_osc_type = "classification"
                    elif osc_type_name == "ThresholdOscillator":
                        internal_osc_type = "threshold"
                    elif osc_type_name == "FeedbackOscillator":
                        internal_osc_type = "residual" # fallback for feedback
                    elif osc_type_name == "SelfLearningOscillator":
                        internal_osc_type = "self_learning"
                    else:
                        internal_osc_type = "residual"

                    if internal_osc_type == "self_learning":
                        osc_data_full = prepare_oscillator_training_data(
                            ohlcv_df,
                            sequence_length=config.OSCILLATOR_SEQ_LEN,
                            train_split=config.TRAIN_TEST_SPLIT
                        )
                        osc_data = {
                            "X_res_test": osc_data_full["X_price_test"],
                            "X_q_test": osc_data_full["X_q_test"]
                        }
                        
                        from signal_model import SelfLearningOscillator
                        oscillator = SelfLearningOscillator(
                            sequence_length=config.OSCILLATOR_SEQ_LEN,
                            lstm_units=config.OSCILLATOR_LSTM_UNITS,
                            dense_units=config.OSCILLATOR_DENSE_UNITS,
                        )
                    else:
                        osc_data = prepare_oscillator_data(
                            residuals, pred_q,
                            sequence_length=config.OSCILLATOR_SEQ_LEN,
                            train_split=config.TRAIN_TEST_SPLIT,
                            oscillator_type=internal_osc_type,
                        )
        
                        if internal_osc_type == "classification":
                            from signal_model import ClassificationOscillator
                            oscillator = ClassificationOscillator(
                                sequence_length=config.OSCILLATOR_SEQ_LEN,
                                lstm_units=config.OSCILLATOR_LSTM_UNITS,
                                dense_units=config.OSCILLATOR_DENSE_UNITS,
                            )
                        elif internal_osc_type == "threshold":
                            from signal_model import ThresholdOscillator
                            oscillator = ThresholdOscillator(
                                sequence_length=config.OSCILLATOR_SEQ_LEN,
                                lstm_units=config.OSCILLATOR_LSTM_UNITS,
                                dense_units=config.OSCILLATOR_DENSE_UNITS,
                            )
                        elif osc_type_name == "FeedbackOscillator":
                            from extended_signal_model import FeedbackOscillator
                            oscillator = FeedbackOscillator(
                                sequence_length=config.OSCILLATOR_SEQ_LEN,
                                lstm_units=config.OSCILLATOR_LSTM_UNITS,
                                dense_units=config.OSCILLATOR_DENSE_UNITS,
                            )
                        else:
                            oscillator = ResidualOscillator(
                                sequence_length=config.OSCILLATOR_SEQ_LEN,
                                lstm_units=config.OSCILLATOR_LSTM_UNITS,
                                dense_units=config.OSCILLATOR_DENSE_UNITS,
                            )
                    
                    oscillator.model = temp_osc
    
                    test_signals = oscillator.predict(
                        osc_data["X_res_test"], osc_data["X_q_test"]
                    )
                    
                    if internal_osc_type == "self_learning" or internal_osc_type == "threshold":
                        signals = {
                            "type": "threshold",
                            "values": [round(float(p[0]), 4) for p in test_signals],
                            "buy_threshold": round(float(test_signals[-1, 1]), 4) if len(test_signals) > 0 else 0.5,
                            "sell_threshold": round(float(test_signals[-1, 2]), 4) if len(test_signals) > 0 else -0.5,
                        }
                    elif internal_osc_type == "classification":
                        # Output format: {"type": "classification", "values": [...], "p_buy": [...], "p_sell": [...]}
                        signals = {
                            "type": "classification",
                            "values": [round(float(p[2] - p[0]), 4) for p in test_signals], # P(Buy) - P(Sell)
                            "p_buy": [round(float(p[2]), 4) for p in test_signals],
                            "p_sell": [round(float(p[0]), 4) for p in test_signals],
                            "p_hold": [round(float(p[1]), 4) for p in test_signals]
                        }

                    else:
                        signals = {
                            "type": "residual",
                            "values": [round(float(s), 4) for s in test_signals.flatten()]
                        }
    
                    # Next signal
                    if primary_mod_type == "extended_mtl":
                        last_X = [x[-1:] for x in data["X_test"]]
                    else:
                        last_X = data["X_test"][-1:]
                    last_ctx = data["ctx_X_test"][-1:] if "ctx_X_test" in data else None
                    last_q = data["q_current_test"][-1:] if data.get("q_current_test") is not None else None
                    next_q = predict_states(primary_predictor, last_X, last_ctx, last_q)
    
                    if internal_osc_type == "self_learning":
                        recent_inputs = osc_data_full["X_price_test"][-1:]
                        next_raw = oscillator.predict(recent_inputs, next_q)
                        signals["type"] = "threshold" # Ensure we use threshold dict format
                    else:
                        recent_residuals = residuals[-config.OSCILLATOR_SEQ_LEN:]
                        recent_residuals = recent_residuals.reshape(1, config.OSCILLATOR_SEQ_LEN, 1).astype(np.float32)
                        next_raw = oscillator.predict(recent_residuals, next_q)
                        
                    if isinstance(signals, dict) and signals["type"] == "classification":
                        next_signal = {
                            "value": float(next_raw[0, 2] - next_raw[0, 0]),
                            "p_buy": float(next_raw[0, 2]),
                            "p_sell": float(next_raw[0, 0]),
                            "p_hold": float(next_raw[0, 1]),
                        }
                    elif isinstance(signals, dict) and signals["type"] == "threshold":
                        next_signal = {
                            "value": float(next_raw[0, 0]),
                            "buy_threshold": float(next_raw[0, 1]),
                            "sell_threshold": float(next_raw[0, 2]),
                        }
                    else:
                        next_signal = float(next_raw[0, 0])
                except Exception as e:
                    logger.warning("Oscillator inference failed: %s", e, exc_info=True)
                    oscillator_error = str(e)
                    signals = {"type": "residual", "values": []}
                    next_signal = 0.0

        # 8. Prepare dates
        test_dates = ohlcv_df.index[chart_rows]
        dates = [d.strftime("%Y-%m-%d %H:%M") if hasattr(d, "strftime") else str(d)
                 for d in test_dates]

        return {
            "ticker": ticker or config.TICKER_PRIMARY,
            "interval": config.DEFAULT_INTERVAL,
            "news_end": news_end,  # Set when the chart stops where the news does.
            "dates": dates,
            "actual_prices": [round(float(p), 4) for p in actual_prices],
            "model_predictions": model_predictions,
            "baseline": {
                "name": "Copy today's close",
                "predicted_prices": [round(float(p), 4) for p in baseline_prices],
                "metrics": _metrics(actual_prices, baseline_prices),
            },
            "bands": _price_bands(candles, test_dates),
            "skipped_models": skipped_models,
            "oscillator_error": oscillator_error,
            "signals": signals,
            "next_signal": next_signal,
            "data_points": len(ohlcv_df),
            "test_points": len(actual_prices),
        }

    except UnknownTicker as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except Exception as e:
        logger.exception("Inference failed")
        return JSONResponse(status_code=500, content={"error": str(e)})


# ── Trading Rules (display only) ──────────────

def _finished_candles(ticker: Optional[str]):
    """All daily candles except today's, which could still change every signal."""
    candles = _fetch_prices(ticker, start="1990-01-01")
    return candles[candles.index < pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()]


@app.get("/api/risk")
def get_risk(ticker: Optional[str] = None):
    """How far the price may move next, and a trend rule that limits losses."""
    try:
        if config.DEFAULT_INTERVAL != "1d":
            raise ValueError("The risk page needs daily prices.")
        candles = _finished_candles(ticker)
        plan = risk_plan(candles)
        if len(plan) < 30:
            raise ValueError("The risk page needs about three years of daily prices.")
    except UnknownTicker as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except ValueError as e:
        return JSONResponse(status_code=409, content={"error": str(e)})
    except Exception as e:
        logger.exception("Working out the risk failed")
        return JSONResponse(status_code=500, content={"error": str(e)})

    close = candles["Close"].astype(float)
    # The newest position has not earned anything yet.
    returns = (close.shift(-1) / close - 1)[plan.index].to_numpy()[:-1]
    year = year_length(candles.index)

    def number(value, digits=4):
        return None if pd.isna(value) else round(float(value), digits)

    def figures(held):
        result = yearly_figures(daily_profit(held, returns), year)
        return {k: number(result[k], 2) for k in ("yearly_return", "worst_fall")}

    ahead = {}
    for name, days in horizons(candles.index).items():
        edges = likely_range(candles, days)
        ahead[name] = {
            "high": number(edges["high"].iloc[-1]), "low": number(edges["low"].iloc[-1]),
            "inside": number(range_score(candles, days, True)["inside"].mean() * 100, 1),
        }
        if days == 1:  # Each charted day shows the range set at the close before it.
            charted = edges.shift(1).loc[plan.index]
    return {
        "ticker": ticker or config.TICKER_PRIMARY,
        "dates": plan.index.strftime("%Y-%m-%d").tolist(),
        "actual_prices": [number(p) for p in close[plan.index]],
        "average": [number(p) for p in plan["average"]],
        "range": {side: [number(p) for p in charted[side]] for side in ("high", "low")},
        "ahead": ahead,
        "against_usual": number(plan["expected"].iloc[-1] / plan["usual"].iloc[-1], 2),
        "positions": plan["trend"].astype(int).tolist(),
        "results": {"rule": figures(plan["trend"].to_numpy()[:-1]), "hold": figures(np.ones(len(returns)))},
    }


def _oscillator_reply(ticker: Optional[str], run):
    """Prices, signals and trades of a built-in oscillator.

    *run* takes the candles and the ticker, and gives the oscillator and its
    positions, plus a dict of extra daily values to send along.
    """
    symbol = ticker or config.TICKER_PRIMARY
    try:
        candles = _finished_candles(symbol)
        oscillator, position, extra = run(candles, symbol)
    except UnknownTicker as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except ValueError as e:
        return JSONResponse(status_code=409, content={"error": str(e)})
    except Exception as e:
        logger.exception("Running the oscillator failed")
        return JSONResponse(status_code=500, content={"error": str(e)})

    close = candles["Close"].astype(float)
    # The newest position has not earned anything yet.
    returns = (close.shift(-1) / close - 1)[oscillator.index].to_numpy()[:-1]
    year = year_length(candles.index)

    def figures(held):
        return {k: round(float(v), 2) for k, v in trading_results(held[:-1], returns, year).items()}

    return {
        "ticker": symbol,
        "dates": oscillator.index.strftime("%Y-%m-%d").tolist(),
        "actual_prices": [round(float(p), 4) for p in close[oscillator.index]],
        "signals": {
            "type": "threshold", "values": [round(float(v), 4) for v in oscillator],
            "buy_threshold": BUY, "sell_threshold": -BUY,
        },
        "positions": position.astype(int).tolist(),
        "results": {
            "both": figures(position), "long": figures(np.maximum(position, 0)),
            "hold": figures(np.ones(len(position))),
        },
        **extra,
    }


@app.get("/api/rules_oscillator")
def get_rules_oscillator(ticker: Optional[str] = None):
    """The biquaternion oscillator on days its networks never saw, and its trades."""
    def run(candles, symbol):
        oscillator = live_oscillator(candles, symbol)
        oscillator = oscillator[oscillator.index.isin(candles.index)]
        return oscillator, trade(oscillator.to_numpy()), {}

    return _oscillator_reply(ticker, run)


@app.get("/api/anomaly_oscillator")
def get_anomaly_oscillator(ticker: Optional[str] = None):
    """Momentum sized by the anomaly score, on days its networks never saw, and its trades."""
    def run(candles, symbol):
        signals = momentum_sizing.live_signals(candles, symbol)
        signals = signals[signals.index.isin(candles.index)]
        position = anomaly_oscillator.trade(signals["sized"].to_numpy())
        # 0 to 100: the share of ordinary days that were less unusual.
        return signals["sized"], position, {
            "anomaly": (signals["anomaly"] * 100).round(1).tolist(),
            # Average size of the next five days' move, in %, and against a usual one.
            "expected_move": signals["move"].round(2).tolist(),
            "against_usual": signals["size"].round(2).tolist(),
        }

    return _oscillator_reply(ticker, run)


@app.get("/api/rules")
async def get_rules(ticker: Optional[str] = None):
    """Well-known trading rules on one asset: daily positions, chart lines and past results."""
    try:
        if config.DEFAULT_INTERVAL != "1d":
            raise ValueError("The trading rules need daily prices.")
        # All history: a few good or bad years make a rule look better or worse than it is.
        candles = _finished_candles(ticker)
        positions = compute_positions(candles).dropna()
        if len(positions) < 30:
            raise ValueError("The trading rules need over a year of daily prices.")
    except UnknownTicker as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except ValueError as e:
        return JSONResponse(status_code=409, content={"error": str(e)})
    except Exception as e:
        logger.exception("Running the trading rules failed")
        return JSONResponse(status_code=500, content={"error": str(e)})

    close = candles["Close"].astype(float)
    lines = compute_lines(candles).loc[positions.index]
    # The newest position has not earned anything yet.
    returns = (close.shift(-1) / close - 1)[positions.index].to_numpy()[:-1]
    year = year_length(candles.index)

    def figures(position):
        result = yearly_figures(daily_profit(position, returns), year)
        return {
            "yearly_return": round(float(result["yearly_return"]), 2),
            "worst_fall": round(float(result["worst_fall"]), 2),
            "invested": round(float((position != 0).mean() * 100), 1),
        }

    return {
        "ticker": ticker or config.TICKER_PRIMARY,
        "dates": positions.index.strftime("%Y-%m-%d").tolist(),
        "actual_prices": [round(float(p), 4) for p in close[positions.index]],
        "holding": figures(np.ones(len(returns))),
        "rules": [
            {
                "key": rule.key, "name": rule.name, "reading": rule.reading, "evidence": rule.evidence,
                "positions": positions[rule.key].astype(int).tolist(),
                "lines": [{"name": n, "prices": [round(float(p), 4) for p in lines[n]]} for n in rule.lines],
                "figures": figures(positions[rule.key].to_numpy()[:-1]),
            }
            for rule in RULES
        ],
    }


# ── News Sentiment (display only) ─────────────

@app.get("/api/sentiment")
async def get_sentiment():
    """Daily news mood beside the Bitcoin price.  Reads stored scores only."""
    try:
        candles, features = news_candles(_fetch_prices(config.NEWS_TICKER))
    except ValueError as e:
        return JSONResponse(status_code=409, content={"error": str(e)})
    except Exception as e:
        logger.exception("Loading the news mood failed")
        return JSONResponse(status_code=500, content={"error": str(e)})
    dates = candles.index.strftime("%Y-%m-%d").tolist()
    has_news = features["has_news"] == 1
    return {
        "ticker": config.NEWS_TICKER,
        "news_end": dates[-1],
        "dates": dates,
        "actual_prices": [round(float(p), 4) for p in candles["Close"]],
        # null marks a day without headlines, which is not the same as neutral.
        "mood": [round(float(v), 4) if ok else None
                 for v, ok in zip(features["sentiment_mean"], has_news)],
        "disagreement": [round(float(v), 4) if ok else None
                         for v, ok in zip(features["sentiment_disagreement"], has_news)],
    }


@app.get("/api/headlines")
async def get_headlines(day: date):
    """The headlines behind one day's mood."""
    rows = headlines_for_day(day.isoformat())
    return {
        "day": day.isoformat(),
        "headlines": [
            {
                "title": r.title,
                "source": r.source,
                # Only web links: the addresses come from an outside dataset.
                "url": r.url if str(r.url).startswith(("https://", "http://")) else None,
                "published_at": r.published_at.strftime("%Y-%m-%d %H:%M"),
                "sentiment": None if pd.isna(r.sentiment) else float(r.sentiment),
            }
            for r in rows.itertuples()
        ],
    }


# ── Training Endpoints ────────────────────────

@app.post("/api/train_oscillator")
async def start_oscillator_training(
    epochs: Optional[int] = Query(None, description="Number of epochs to train"),
    primary_model_name: str = Query(..., description="Name of the primary model to attach to"),
    oscillator_type: str = Query("classification", description="Type of oscillator to train"),
    ticker: Optional[str] = Query(None, description="Ticker to train on; defaults to config"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
):
    """Start background training for an oscillator standalone."""
    if TRAINING_STATE["is_training"]:
        return JSONResponse(status_code=409, content={"error": "Training already in progress"})

    osc_epochs = epochs or config.OSCILLATOR_EPOCHS

    def _train_osc_background():
        try:
            TRAINING_STATE["is_training"] = True
            TRAINING_STATE["phase"] = "oscillator"
            TRAINING_STATE["epoch"] = 0
            TRAINING_STATE["total_epochs"] = osc_epochs
            TRAINING_STATE["history"] = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}
            TRAINING_STATE["logs"] = [f"[SYSTEM] Starting oscillator-only pipeline..."]
            TRAINING_STATE["progress_log"] = ""
            TRAINING_STATE["error"] = None

            # 1. Fetch data
            TRAINING_STATE["logs"].append("[SYSTEM] Fetching market data...")
            ohlcv_df = _fetch_prices(ticker)
            
            # Load Primary Model
            TRAINING_STATE["logs"].append(f"[SYSTEM] Loading primary model: {primary_model_name}...")
            model_path = os.path.join(config.MODEL_SAVE_DIR, primary_model_name)
            temp_model = tf.keras.models.load_model(model_path, compile=False)
            primary_predictor, arch_type, dual_stream = wrap_loaded_model(temp_model, primary_model_name)
            
            seq_len = config.SEQUENCE_LENGTH
            try:
                input_shape = temp_model.inputs[0].shape
                if len(input_shape) >= 2 and input_shape[1] is not None:
                    seq_len = int(input_shape[1])
            except Exception as e:
                pass
                
            # Prepare data
            TRAINING_STATE["logs"].append("[SYSTEM] Preparing data for residuals...")
            sentiment_df = None
            if uses_sentiment(temp_model):
                ohlcv_df, sentiment_df = _news_window(ohlcv_df, ticker)
            data = _prepare(ohlcv_df, arch_type, seq_len, dual_stream, sentiment_df)
                
            # Compute Residuals
            TRAINING_STATE["logs"].append("[OSCILLATOR] Computing residuals...")
            residuals, pred_q = compute_residuals(
                primary_predictor, scaler=data["scaler"], **stack_train_test(data)
            )
            
            if oscillator_type == "self_learning":
                osc_data = prepare_oscillator_training_data(
                    ohlcv_df,
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    train_split=config.TRAIN_TEST_SPLIT
                )
            else:
                osc_data = prepare_oscillator_data(
                    residuals, pred_q,
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    train_split=config.TRAIN_TEST_SPLIT,
                    oscillator_type=oscillator_type,
                )
            
            TRAINING_STATE["logs"].append(f"[OSCILLATOR] Building {oscillator_type} oscillator...")
            if arch_type == "extended_mtl" and oscillator_type == "residual":
                from extended_signal_model import FeedbackOscillator
                oscillator = FeedbackOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                )
            elif oscillator_type == "classification":
                from signal_model import ClassificationOscillator
                oscillator = ClassificationOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                )
            elif oscillator_type == "threshold":
                from signal_model import ThresholdOscillator
                oscillator = ThresholdOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                )
            elif oscillator_type == "self_learning":
                from signal_model import SelfLearningOscillator
                oscillator = SelfLearningOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                )
            else:
                oscillator = ResidualOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                )
                
            oscillator.build_model()
            
            TRAINING_STATE["logs"].append(f"[OSCILLATOR] Starting training — {osc_epochs} epochs")
            osc_cb = TrainingStateCallback(phase="oscillator")
            
            import datetime
            dateStr = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
            save_path = os.path.join(config.MODEL_SAVE_DIR, f"osc_{oscillator_type}_{dateStr}.keras")
            
            oscillator.train(
                osc_data,
                epochs=osc_epochs,
                batch_size=config.BATCH_SIZE,
                validation_split=config.VALIDATION_SPLIT,
                save_best=True,
                model_path=save_path,
                callbacks=[osc_cb]
            )
            
            # Evaluate
            metrics = oscillator.evaluate(osc_data)
            metrics_str = ", ".join(f"{k}: {v:.6f}" for k, v in metrics.items())
            TRAINING_STATE["logs"].append(f"[OSCILLATOR] Test Metrics: {metrics_str}")
            
            ACTIVE_MODELS["primary"] = primary_model_name
            ACTIVE_MODELS["oscillator"] = os.path.basename(save_path)
            
            TRAINING_STATE["is_training"] = False
            TRAINING_STATE["logs"].append("[SYSTEM] Background oscillator training complete.")
            
        except Exception as e:
            logger.exception("Oscillator training pipeline failed")
            TRAINING_STATE["is_training"] = False
            TRAINING_STATE["error"] = str(e)
            TRAINING_STATE["logs"].append(f"[ERROR] {str(e)}")
            
    background_tasks.add_task(_train_osc_background)
    return {"status": "ok", "message": "Oscillator training started in background"}


@app.post("/api/train")
async def start_training(
    epochs: Optional[int] = None,
    oscillator_epochs: Optional[int] = None,
    model_name: Optional[str] = Query("best_model", description="Base name for saved models"),
    model_type: Optional[str] = Query(None, description="Model architecture type"),
    oscillator_type: Optional[str] = Query("residual", description="Oscillator architecture type"),
    ticker: Optional[str] = Query(None, description="Ticker to train on; defaults to config"),
    sentiment: bool = False,
):
    """Start background training for both primary and oscillator models."""
    if TRAINING_STATE["is_training"]:
        raise HTTPException(status_code=409, detail="Training already in progress")

    train_epochs = epochs or config.EPOCHS
    osc_epochs = oscillator_epochs or config.OSCILLATOR_EPOCHS
    arch_type = model_type or config.MODEL_TYPE
    osc_arch_type = oscillator_type or "residual"

    def _train_background():
        try:
            TRAINING_STATE["is_training"] = True
            TRAINING_STATE["phase"] = "primary"
            TRAINING_STATE["epoch"] = 0
            TRAINING_STATE["total_epochs"] = train_epochs
            TRAINING_STATE["history"] = {"loss": [], "val_loss": [], "mae": [], "val_mae": []}
            TRAINING_STATE["logs"] = [f"[SYSTEM] Starting training pipeline..."]
            TRAINING_STATE["progress_log"] = ""
            TRAINING_STATE["error"] = None

            # 1. Fetch data
            TRAINING_STATE["logs"].append("[SYSTEM] Fetching market data...")
            ohlcv_df = _fetch_prices(ticker)
            TRAINING_STATE["logs"].append(f"[SYSTEM] Data loaded: {len(ohlcv_df)} data points")

            # 2. Prepare training data
            TRAINING_STATE["logs"].append("[SYSTEM] Preparing training sequences...")
            sentiment_df = None
            if sentiment:
                ohlcv_df, sentiment_df = _news_window(ohlcv_df, ticker)
                TRAINING_STATE["logs"].append(
                    f"[SYSTEM] Using news sentiment: {len(ohlcv_df)} days, "
                    f"up to {ohlcv_df.index[-1]:%Y-%m-%d}"
                )
            data = _prepare(
                ohlcv_df, arch_type, config.SEQUENCE_LENGTH, config.DUAL_STREAM, sentiment_df
            )
            info = data["encoding_info"]
            TRAINING_STATE["logs"].append(
                f"[SYSTEM] Sequences ready — Train: {info['train_samples']}, Test: {info['test_samples']}"
            )

            # 3. Build primary model
            TRAINING_STATE["logs"].append("[SYSTEM] Building primary model...")
            predictor = build_primary_model(arch_type, sentiment=sentiment)
            params = predictor.model.count_params()
            TRAINING_STATE["logs"].append(f"[SYSTEM] Model built — {params:,} parameters")

            # 4. Train primary model
            use_dual = config.DUAL_STREAM
            if use_dual and "ctx_X_train" in data:
                X_train = [data["X_train"], data["ctx_X_train"]]
                X_test = [data["X_test"], data["ctx_X_test"]]
            else:
                X_train = data["X_train"]
                X_test = data["X_test"]

            TRAINING_STATE["logs"].append(f"[PRIMARY] Starting training — {train_epochs} epochs")
            primary_cb = TrainingStateCallback(phase="primary")

            save_path = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}.keras")
            predictor.train(
                X_train, data["y_train"],
                epochs=train_epochs,
                batch_size=config.BATCH_SIZE,
                validation_split=config.VALIDATION_SPLIT,
                save_best=True,
                model_path=save_path,
                callbacks=[primary_cb],
            )

            # Evaluate primary
            metrics = predictor.evaluate(X_test, data["y_test"])
            TRAINING_STATE["logs"].append(
                f"[PRIMARY] Test Loss: {metrics['loss']:.6f}, Test MAE: {metrics['mae']:.6f}"
            )

            # 5. Train oscillator
            TRAINING_STATE["phase"] = "oscillator"
            TRAINING_STATE["epoch"] = 0
            TRAINING_STATE["total_epochs"] = osc_epochs
            TRAINING_STATE["logs"].append("[OSCILLATOR] Computing residuals...")

            residuals, pred_q = compute_residuals(
                predictor, scaler=data["scaler"], **stack_train_test(data)
            )

            if osc_arch_type == "self_learning":
                osc_data = prepare_oscillator_training_data(
                    ohlcv_df,
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    train_split=config.TRAIN_TEST_SPLIT
                )
            else:
                osc_data = prepare_oscillator_data(
                    residuals, pred_q,
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    train_split=config.TRAIN_TEST_SPLIT,
                    oscillator_type=osc_arch_type,
                )

            if arch_type == "extended_mtl" and osc_arch_type == "residual":
                from extended_signal_model import FeedbackOscillator
                oscillator = FeedbackOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                    learning_rate=config.OSCILLATOR_LEARNING_RATE,
                )
            elif osc_arch_type == "classification":
                from signal_model import ClassificationOscillator
                oscillator = ClassificationOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                    learning_rate=config.OSCILLATOR_LEARNING_RATE,
                )
            elif osc_arch_type == "threshold":
                from signal_model import ThresholdOscillator
                oscillator = ThresholdOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                    learning_rate=config.OSCILLATOR_LEARNING_RATE,
                )
            elif osc_arch_type == "self_learning":
                from signal_model import SelfLearningOscillator
                oscillator = SelfLearningOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                    learning_rate=config.OSCILLATOR_LEARNING_RATE,
                )
            else:
                oscillator = ResidualOscillator(
                    sequence_length=config.OSCILLATOR_SEQ_LEN,
                    lstm_units=config.OSCILLATOR_LSTM_UNITS,
                    dense_units=config.OSCILLATOR_DENSE_UNITS,
                    learning_rate=config.OSCILLATOR_LEARNING_RATE,
                )
            oscillator.build_model()

            TRAINING_STATE["logs"].append(f"[OSCILLATOR] Starting training — {osc_epochs} epochs")
            osc_cb = TrainingStateCallback(phase="oscillator")
            osc_save_path = os.path.join(config.MODEL_SAVE_DIR, f"{model_name}_oscillator.keras")

            oscillator.train(
                osc_data,
                epochs=osc_epochs,
                batch_size=config.BATCH_SIZE,
                validation_split=config.VALIDATION_SPLIT,
                save_best=True,
                model_path=osc_save_path,
                callbacks=[osc_cb],
            )

            osc_metrics = oscillator.evaluate(osc_data)
            TRAINING_STATE["logs"].append(
                f"[OSCILLATOR] Test Loss: {osc_metrics.get('loss', 0):.6f}"
            )

            # 6. Done
            TRAINING_STATE["phase"] = "complete"
            TRAINING_STATE["is_training"] = False
            TRAINING_STATE["logs"].append("[SYSTEM] ✓ Training pipeline complete!")

        except Exception as e:
            TRAINING_STATE["phase"] = "error"
            TRAINING_STATE["is_training"] = False
            TRAINING_STATE["error"] = str(e)
            TRAINING_STATE["logs"].append(f"[ERROR] {str(e)}")
            logger.exception("Background training failed")

    thread = threading.Thread(target=_train_background, daemon=True)
    thread.start()
    return {"status": "started", "epochs": train_epochs, "oscillator_epochs": osc_epochs}


@app.get("/api/training_status")
async def training_status():
    """Return current training state for real-time UI polling."""
    return TRAINING_STATE


# ── Model Management ──────────────────────────

@app.get("/api/models")
async def list_models():
    """List all saved model files."""
    models = []
    model_dir = config.MODEL_SAVE_DIR
    if os.path.isdir(model_dir):
        for fname in sorted(os.listdir(model_dir)):
            if fname.endswith(".keras"):
                fpath = os.path.join(model_dir, fname)
                stat = os.stat(fpath)
                models.append({
                    "filename": fname,
                    "size_bytes": stat.st_size,
                    "size_human": _human_size(stat.st_size),
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "is_active_primary": fname == ACTIVE_MODELS["primary"],
                    "is_active_oscillator": fname == ACTIVE_MODELS["oscillator"],
                })
    return {"models": models, "active": ACTIVE_MODELS}


@app.post("/api/upload_model")
async def upload_model(
    file: UploadFile = File(...),
    model_type: str = Query("primary", pattern="^(primary|oscillator)$"),
):
    """Upload a .keras model file."""
    if not file.filename.endswith(".keras"):
        raise HTTPException(status_code=400, detail="Only .keras files are accepted")

    dest = os.path.join(config.MODEL_SAVE_DIR, file.filename)
    with open(dest, "wb") as f:
        content = await file.read()
        f.write(content)

    # Optionally set as active
    ACTIVE_MODELS[model_type] = file.filename

    return {
        "status": "ok",
        "filename": file.filename,
        "size_bytes": len(content),
        "model_type": model_type,
    }


@app.post("/api/activate_model")
async def activate_model(
    filename: str = Query(...),
    model_type: str = Query("primary", pattern="^(primary|oscillator)$"),
):
    """Set a saved model as the active primary or oscillator model."""
    fpath = os.path.join(config.MODEL_SAVE_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail=f"Model not found: {filename}")

    ACTIVE_MODELS[model_type] = filename
    return {"status": "ok", "model_type": model_type, "filename": filename}


@app.delete("/api/models/{filename}")
async def delete_model(filename: str):
    """Delete a saved model file."""
    fpath = os.path.join(config.MODEL_SAVE_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail=f"Model not found: {filename}")

    # Don't allow deleting the active model
    if filename == ACTIVE_MODELS["primary"] or filename == ACTIVE_MODELS["oscillator"]:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete active model '{filename}'. Activate a different model first."
        )

    os.remove(fpath)
    return {"status": "deleted", "filename": filename}


@app.get("/api/models/{filename}/download")
async def download_model(filename: str):
    """Download a saved model file."""
    fpath = os.path.join(config.MODEL_SAVE_DIR, filename)
    if not os.path.exists(fpath):
        raise HTTPException(status_code=404, detail=f"Model not found: {filename}")
    return FileResponse(fpath, filename=filename, media_type="application/octet-stream")


# ── Helpers ───────────────────────────────────

def _human_size(size_bytes: int) -> str:
    """Convert bytes to human-readable string."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.1f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.1f} TB"

from fastapi import Request

@app.get("/{full_path:path}", response_class=HTMLResponse)
async def serve_frontend(request: Request, full_path: str):
    """Serve the React app for all non-API routes."""
    if full_path.startswith("api/"):
        raise HTTPException(status_code=404, detail="API route not found")
        
    # Fonts and icons sit beside index.html; never serve anything outside the build.
    static_root = os.path.realpath(STATIC_DIR)
    asset_path = os.path.realpath(os.path.join(static_root, full_path))
    if asset_path.startswith(static_root + os.sep) and os.path.isfile(asset_path):
        return FileResponse(asset_path)

    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse(content="React build not found. Run 'npm run build' in web directory.")


# ──────────────────────────────────────────────
# Run with: uvicorn api:app --host 127.0.0.1 --port 8000
# ──────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=True)
