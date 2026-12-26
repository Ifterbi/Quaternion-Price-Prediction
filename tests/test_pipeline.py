"""
Offline tests for the price pipeline.  No network and no saved models needed.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import unittest
from unittest import mock

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import config
from extended_encoder import prepare_extended_training_data
from model_analysis import (
    persistence_baseline,
    simulate_autoregressive,
    simulate_teacher_forcing,
    skill_score,
)
from oscillator_data import prepare_oscillator_training_data
from quaternion_encoder import (
    compose_next_quaternion,
    compute_quaternion_path,
    compute_residuals,
    decode_quaternion_to_price,
    encode_dataframe,
    prepare_oscillator_data,
    prepare_training_data,
    stack_train_test,
)

SEQ = 10


def make_ohlcv(n=160, seed=0):
    """Random-walk candles whose open differs clearly from the close."""
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0.002, 0.03, n))
    open_ = close * (1 + rng.uniform(-0.02, 0.02, n))
    return pd.DataFrame(
        {
            "Open": open_,
            "High": np.maximum(open_, close) * 1.01,
            "Low": np.minimum(open_, close) * 0.99,
            "Close": close,
            "Volume": rng.uniform(1e3, 5e3, n),
        },
        index=pd.date_range("2024-01-01", periods=n),
    )


def prepare(kind, df):
    if kind == "extended":
        return prepare_extended_training_data(df, sequence_length=SEQ)
    return prepare_training_data(df, sequence_length=SEQ, dual_stream=(kind == "dual"))


class PerfectPredictor:
    """Returns the training targets, as an ideal model would."""

    def __init__(self, targets, dual_stream=False):
        self.targets = targets
        self.dual_stream = dual_stream

    def predict(self, X):
        n = len(X[0]) if isinstance(X, list) else len(X)
        return self.targets[:n]


def targets_of(data, part):
    y = data[f"y_{part}"]
    return y["out_main"] if isinstance(y, dict) else y


KINDS = ("single", "dual", "extended")


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.df = make_ohlcv()
        self.close = self.df["Close"].to_numpy()

    def test_perfect_model_decodes_to_real_next_closes(self):
        for kind in KINDS:
            with self.subTest(kind):
                data = prepare(kind, self.df)
                predicted = simulate_teacher_forcing(
                    PerfectPredictor(targets_of(data, "test"), kind == "dual"),
                    data["scaler"],
                    data["X_test"],
                    ctx_X_test=data.get("ctx_X_test"),
                    q_current=data.get("q_current_test"),
                )
                np.testing.assert_allclose(
                    predicted, self.close[data["test_target_rows"]], rtol=1e-4
                )

    def test_test_set_ends_on_newest_row(self):
        for kind in KINDS:
            with self.subTest(kind):
                rows = prepare(kind, self.df)["test_target_rows"]
                self.assertEqual(rows[-1], len(self.df) - 1)
                np.testing.assert_array_equal(np.diff(rows), 1)

    def test_target_close_is_not_visible_to_the_model(self):
        """Changing the newest candle must not change the inputs that predict it."""
        changed = self.df.copy()
        changed.iloc[-1] = changed.iloc[-1] * 3
        for kind in KINDS:
            with self.subTest(kind):
                a, b = prepare(kind, self.df), prepare(kind, changed)
                xa, xb = a["X_test"], b["X_test"]
                pairs = zip(xa, xb) if isinstance(xa, list) else [(xa, xb)]
                for left, right in pairs:
                    np.testing.assert_array_equal(left[-1], right[-1])
                if kind == "dual":
                    np.testing.assert_array_equal(a["ctx_X_test"][-1], b["ctx_X_test"][-1])
                    np.testing.assert_array_equal(a["q_current_test"][-1], b["q_current_test"][-1])

    def test_newest_context_is_from_the_current_day(self):
        """The last context row describes the day whose close is already known."""
        marked = np.arange(len(self.df) * 5, dtype=float).reshape(-1, 5)
        target = "quaternion_encoder.compute_context_features"
        for kind in ("dual", "extended"):
            with self.subTest(kind), mock.patch(target, return_value=marked):
                data = prepare(kind, self.df)
                scaled = data["ctx_X_test"] if kind == "dual" else data["X_test"][1]
                newest = data["context_scaler"].inverse_transform(scaled[:, -1, :])
                np.testing.assert_allclose(newest, marked[data["test_target_rows"] - 1], rtol=1e-4)

    def test_residuals_are_zero_for_a_perfect_model(self):
        for kind in KINDS:
            with self.subTest(kind):
                data = prepare(kind, self.df)
                y = np.concatenate([targets_of(data, "train"), targets_of(data, "test")])
                residuals, _ = compute_residuals(
                    PerfectPredictor(y, kind == "dual"),
                    scaler=data["scaler"],
                    **stack_train_test(data),
                )
                self.assertLess(np.abs(residuals).max(), 0.01)

    def test_autoregressive_path_applies_deltas_to_running_state(self):
        data = prepare("dual", self.df)
        deltas = iter(data["y_test"])

        class Stepper:
            dual_stream = True

            def predict(self, X):
                return next(deltas)[None, :]

        predicted = simulate_autoregressive(
            Stepper(),
            data["scaler"],
            data["X_test"][:1],
            n_steps=len(data["y_test"]),
            initial_context=data["ctx_X_test"][:1],
            initial_state=data["q_current_test"][:1],
        )
        np.testing.assert_allclose(predicted, self.close[data["test_target_rows"]], rtol=1e-6)


class EncodingTests(unittest.TestCase):
    def test_compose_inverts_path(self):
        scaled, _ = encode_dataframe(make_ohlcv())
        np.testing.assert_allclose(
            compose_next_quaternion(scaled[:-1], compute_quaternion_path(scaled)),
            scaled[1:],
            atol=1e-9,
        )

    def test_decode_returns_close(self):
        df = make_ohlcv()
        scaled, scaler = encode_dataframe(df)
        np.testing.assert_allclose(decode_quaternion_to_price(scaled, scaler), df["Close"])


class LeakageTests(unittest.TestCase):
    def test_test_period_prices_do_not_affect_training_data(self):
        df = make_ohlcv()
        makers = {kind: (lambda d, k=kind: prepare(k, d)) for kind in KINDS}
        makers["oscillator"] = lambda d: prepare_oscillator_training_data(d, sequence_length=SEQ)
        for kind, make in makers.items():
            with self.subTest(kind):
                base = make(df)
                if kind == "oscillator":
                    first_test_row = SEQ + 1 + len(base["y_train"])
                    keys = ["X_price_train", "X_q_train", "y_train"]
                else:
                    first_test_row = base["test_target_rows"][0]
                    keys = ["X_train", "y_train"]
                changed = df.copy()
                changed.iloc[first_test_row:] = changed.iloc[first_test_row:] * 10
                other = make(changed)
                for key in keys:
                    a, b = base[key], other[key]
                    if isinstance(a, dict):
                        a, b = list(a.values()), list(b.values())
                    if not isinstance(a, list):
                        a, b = [a], [b]
                    for left, right in zip(a, b):
                        np.testing.assert_array_equal(left, right)

    def test_residual_oscillator_targets_ignore_test_period(self):
        residuals = np.random.default_rng(1).normal(size=100)
        states = np.zeros((100, 4))
        base = prepare_oscillator_data(residuals, states, sequence_length=SEQ)
        changed = residuals.copy()
        changed[SEQ + len(base["y_train"]):] *= 50
        other = prepare_oscillator_data(changed, states, sequence_length=SEQ)
        np.testing.assert_array_equal(base["y_train"], other["y_train"])


class BaselineTests(unittest.TestCase):
    def test_baseline_copies_previous_close(self):
        np.testing.assert_array_equal(
            persistence_baseline(np.array([1.0, 2.0, 4.0, 8.0]), np.array([1, 3])), [1.0, 4.0]
        )

    def test_skill_sign(self):
        actual, base = np.array([10.0, 12.0]), np.array([9.0, 10.0])
        self.assertEqual(skill_score(actual, actual, base), 1.0)
        self.assertEqual(skill_score(actual, base, base), 0.0)
        self.assertLess(skill_score(actual, np.array([0.0, 0.0]), base), 0)


class ApiTests(unittest.TestCase):
    """Runs the real endpoint on synthetic candles with untrained models."""

    @classmethod
    def setUpClass(cls):
        import asyncio
        import json
        import tempfile

        import api
        import model_factory
        from tensorflow.keras.models import Model

        cls.df = make_ohlcv(n=200)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        for patcher in (
            mock.patch.object(config, "MODEL_SAVE_DIR", cls.tmp.name),
            mock.patch.object(api, "fetch_bitcoin_data", lambda **kwargs: cls.df),
        ):
            patcher.start()
            cls.addClassCleanup(patcher.stop)

        def save(name, model):
            model.save(os.path.join(cls.tmp.name, name))

        for model_type in ("lstm", "mtl", "extended_mtl"):
            save(f"{model_type}.keras", model_factory.build_primary_model(model_type).model)
        with mock.patch.object(config, "DUAL_STREAM", False):
            save("lstm_single.keras", model_factory.build_primary_model("lstm").model)
        with mock.patch("mtl_model.MODEL_TARGET_SUFFIX", ""):
            save("old.keras", model_factory.build_primary_model("mtl").model)
        with mock.patch("lstm_model.Model", lambda **kw: Model(
            **{**kw, "name": "DualStreamQuaternionLSTM" + config.MODEL_TARGET_SUFFIX}
        )):
            save("lagged.keras", model_factory.build_primary_model("lstm").model)
        from signal_model import ResidualOscillator
        save("osc.keras", ResidualOscillator(config.OSCILLATOR_SEQ_LEN).build_model())
        with mock.patch("signal_model.MODEL_TARGET_SUFFIX", ""):
            save("old_osc.keras", ResidualOscillator(config.OSCILLATOR_SEQ_LEN).build_model())

        def call(models, oscillator="osc.keras"):
            result = asyncio.run(api.get_prediction_data(models, oscillator, None))
            if isinstance(result, dict):
                return 200, result
            return result.status_code, json.loads(result.body)

        cls.call = staticmethod(call)

    def test_chart_shows_real_closes_for_every_model(self):
        names = ["lstm.keras", "mtl.keras", "extended_mtl.keras", "lstm_single.keras"]
        status, body = self.call(names)
        self.assertEqual(status, 200, body)
        n = len(body["dates"])
        expected = self.df["Close"].iloc[-n:]
        np.testing.assert_allclose(body["actual_prices"], expected, atol=1e-3)
        self.assertEqual(body["dates"][-1], expected.index[-1].strftime("%Y-%m-%d %H:%M"))
        np.testing.assert_allclose(
            body["baseline"]["predicted_prices"], self.df["Close"].shift(1).iloc[-n:], atol=1e-3
        )
        self.assertEqual([m["name"] for m in body["model_predictions"]], names)
        for m in body["model_predictions"]:
            self.assertEqual(len(m["predicted_prices"]), n)
            self.assertIn("skill_vs_baseline", m)
        self.assertIsNone(body["oscillator_error"])
        self.assertGreater(len(body["signals"]["values"]), 0)

    def test_saved_model_decides_its_own_input_format(self):
        """Toggling DUAL_STREAM later must not change how a saved model is fed."""
        def prices(name, dual_setting):
            with mock.patch.object(config, "DUAL_STREAM", dual_setting):
                _, body = self.call([name])
            return body["model_predictions"][0]["predicted_prices"]

        for name in ("lstm.keras", "lstm_single.keras"):
            with self.subTest(name):
                self.assertEqual(prices(name, True), prices(name, False))

    def test_single_stream_model_is_fed_states_not_deltas(self):
        import api
        with mock.patch.object(api, "prepare_training_data", wraps=api.prepare_training_data) as spy:
            self.call(["lstm_single.keras"])
        self.assertFalse(spy.call_args.kwargs["dual_stream"])

    def test_old_model_is_refused_with_a_reason(self):
        status, body = self.call(["old.keras"])
        self.assertEqual(status, 409)
        self.assertIn("retrain", body["error"])

    def test_model_trained_on_late_context_is_refused(self):
        status, body = self.call(["lagged.keras"])
        self.assertEqual(status, 409)
        self.assertIn("a day late", body["error"])

    def test_old_model_is_skipped_next_to_a_current_one(self):
        status, body = self.call(["old.keras", "lstm.keras"])
        self.assertEqual(status, 200)
        self.assertEqual([m["name"] for m in body["skipped_models"]], ["old.keras"])
        self.assertEqual([m["name"] for m in body["model_predictions"]], ["lstm.keras"])

    def test_old_oscillator_is_reported(self):
        status, body = self.call(["lstm.keras"], "old_osc.keras")
        self.assertEqual(status, 200)
        self.assertIn("retrain", body["oscillator_error"])


if __name__ == "__main__":
    unittest.main()
