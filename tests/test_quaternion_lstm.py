"""
Offline tests for the quaternion LSTM layer.

Run from the project root:
    python -m unittest discover tests
"""

import os
import sys
import tempfile
import unittest

import numpy as np
import tensorflow as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import quaternion_ops
from quaternion_lstm import BiquaternionLSTM, QuaternionLSTM, QuaternionOrthogonal, to_real_matrix


class HamiltonProduct(unittest.TestCase):
    def test_matrix_matches_the_quaternion_library(self):
        rng = np.random.default_rng(0)
        weights = rng.normal(size=(4, 3, 1, 2))  # 3 quaternions in, 2 out.
        x = rng.normal(size=(3, 4))
        result = (x.reshape(1, 12) @ to_real_matrix(tf.constant(weights)).numpy()).reshape(2, 4)
        for out in range(2):
            expected = sum(
                quaternion_ops.to_array(quaternion_ops.hamilton_product(
                    quaternion_ops.from_array(weights[:, i, 0, out]), quaternion_ops.from_array(x[i])))
                for i in range(3))
            np.testing.assert_allclose(result[out], expected)


class BiquaternionProduct(unittest.TestCase):
    # A biquaternion is also a 2 x 2 complex matrix, and products must agree.
    UNITS = np.array([[[1, 0], [0, 1]], [[1j, 0], [0, -1j]], [[0, 1], [-1, 0]], [[0, 1j], [1j, 0]]])

    def as_matrix(self, b):
        return np.tensordot(b[:4] + 1j * b[4:], self.UNITS, 1)

    def test_matches_complex_matrices(self):
        rng = np.random.default_rng(0)
        for _ in range(5):
            weight, x = rng.normal(size=(2, 8))
            result = x @ to_real_matrix(tf.constant(weight.reshape(8, 1, 1, 1))).numpy()
            np.testing.assert_allclose(self.as_matrix(result), self.as_matrix(weight) @ self.as_matrix(x))


class Layer(unittest.TestCase):
    def setUp(self):
        tf.keras.utils.set_random_seed(0)
        self.x = np.random.default_rng(0).normal(size=(5, 7, 12)).astype("float32")

    def test_same_as_keras_lstm_with_the_same_real_matrices(self):
        layer = QuaternionLSTM(4)
        ours = layer(self.x)
        keras_lstm = tf.keras.layers.LSTM(16)
        keras_lstm.build(self.x.shape)
        np.testing.assert_array_equal(layer.bias.numpy().ravel(), keras_lstm.get_weights()[2])
        keras_lstm.set_weights([
            to_real_matrix(tf.convert_to_tensor(layer.kernel)),
            to_real_matrix(tf.convert_to_tensor(layer.recurrent_kernel)),
            layer.bias.numpy().ravel(),
        ])
        np.testing.assert_allclose(ours, keras_lstm(self.x), atol=1e-5)

    def test_recurrent_weights_start_orthogonal(self):
        weights = QuaternionOrthogonal()((4, 5, 2, 5), dtype="float32")
        matrix = to_real_matrix(weights).numpy()
        for gate in (matrix[:, :20], matrix[:, 20:]):
            np.testing.assert_allclose(gate @ gate.T, np.eye(20), atol=1e-5)

    def test_every_weight_is_trained(self):
        layer = QuaternionLSTM(4)
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(layer(self.x) ** 2)
        for grad in tape.gradient(loss, layer.trainable_variables):
            self.assertTrue(np.all(grad.numpy() != 0))

    def test_biquaternion_layer(self):
        x = self.x[..., :8]
        layer = BiquaternionLSTM(3)
        with tf.GradientTape() as tape:
            ours = layer(x)
            loss = tf.reduce_sum(ours ** 2)
        for grad in tape.gradient(loss, layer.trainable_variables):
            self.assertTrue(np.all(grad.numpy() != 0))
        self.assertEqual(layer.kernel.shape, (8, 1, 4, 3))
        keras_lstm = tf.keras.layers.LSTM(24)
        keras_lstm.build(x.shape)
        keras_lstm.set_weights([
            to_real_matrix(tf.convert_to_tensor(layer.kernel)),
            to_real_matrix(tf.convert_to_tensor(layer.recurrent_kernel)),
            layer.bias.numpy().ravel(),
        ])
        np.testing.assert_allclose(ours, keras_lstm(x), atol=1e-5)
        gate = to_real_matrix(QuaternionOrthogonal()((8, 3, 1, 3), dtype="float32")).numpy()
        np.testing.assert_allclose(gate @ gate.T, np.eye(24), atol=1e-5)
        with self.assertRaises(ValueError):
            BiquaternionLSTM(3)(self.x)

    def test_columns_must_come_in_fours(self):
        with self.assertRaises(ValueError):
            QuaternionLSTM(4)(self.x[..., :10])

    def test_save_and_load(self):
        model = tf.keras.Sequential([tf.keras.layers.Input((7, 12)), QuaternionLSTM(4)])
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "model.keras")
            model.save(path)
            loaded = tf.keras.models.load_model(path)
        np.testing.assert_allclose(model.predict(self.x, verbose=0), loaded.predict(self.x, verbose=0))


if __name__ == "__main__":
    unittest.main()
