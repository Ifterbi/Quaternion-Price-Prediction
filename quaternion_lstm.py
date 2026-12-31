"""
Quaternion and biquaternion LSTM layers.

An ordinary LSTM multiplies its inputs by a matrix in which every weight is
free.  Here the inputs and the state are quaternions, and every weight is a
quaternion applied with the Hamilton product.  The same four numbers are reused
for all four parts, so a layer needs about a quarter of the weights.

The gates act on each part separately, as in Parcollet et al. (2019),
"Quaternion Recurrent Neural Networks".

A biquaternion is a quaternion whose four parts are complex numbers: a + I*b,
with a and b quaternions, so eight real numbers.  I commutes with i, j and k,
and I*I = -1.  Its layer reuses eight numbers for all eight parts.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

GATES = 4  # Input, forget, cell, output: the order Keras' own LSTM uses.

# HAMILTON[c, p, q]: how much of part q the product (unit c) * (unit p) has.
HAMILTON = np.zeros((4, 4, 4), dtype="float32")
for _c, _p, _q, _sign in [
    (0, 0, 0, 1), (0, 1, 1, 1), (0, 2, 2, 1), (0, 3, 3, 1),
    (1, 0, 1, 1), (1, 1, 0, -1), (1, 2, 3, 1), (1, 3, 2, -1),
    (2, 0, 2, 1), (2, 1, 3, -1), (2, 2, 0, -1), (2, 3, 1, 1),
    (3, 0, 3, 1), (3, 1, 2, 1), (3, 2, 1, -1), (3, 3, 0, -1),
]:
    HAMILTON[_c, _p, _q] = _sign

# The same for biquaternions, stored as a then b.
BIQUATERNION = np.zeros((8, 8, 8), dtype="float32")
BIQUATERNION[:4, :4, :4] = HAMILTON   # a * a
BIQUATERNION[:4, 4:, 4:] = HAMILTON   # a * Ib
BIQUATERNION[4:, :4, 4:] = HAMILTON   # Ib * a
BIQUATERNION[4:, 4:, :4] = -HAMILTON  # Ib * Ib

PRODUCTS = {4: HAMILTON, 8: BIQUATERNION}


def to_real_matrix(weights):
    """The real matrix M for which ``x @ M`` is the product with *weights*.

    ``weights`` has shape ``(parts, n_in, gates, n_out)``, with 4 parts for
    quaternions and 8 for biquaternions.  The result has shape
    ``(parts * n_in, gates * parts * n_out)``, with the parts of each number
    side by side.
    """
    parts, n_in, gates, n_out = weights.shape
    blocks = tf.einsum("cagn,cpq->apgnq", weights, tf.constant(PRODUCTS[parts], weights.dtype))
    return tf.reshape(blocks, (parts * n_in, gates * parts * n_out))


@keras.utils.register_keras_serializable()
class QuaternionGlorot(keras.initializers.Initializer):
    """Gives the real matrix the spread that Glorot initialisation would."""

    def __call__(self, shape, dtype=None):
        parts, n_in, _, n_out = shape
        return keras.random.normal(shape, stddev=(2 / (parts * n_in + parts * n_out)) ** 0.5, dtype=dtype)


@keras.utils.register_keras_serializable()
class QuaternionOrthogonal(keras.initializers.Initializer):
    """Makes each gate's real matrix orthogonal, as Keras does for its LSTM."""

    def __call__(self, shape, dtype=None):
        size, n, gates, _ = shape
        parts = []
        for _ in range(gates):
            matrix = to_real_matrix(keras.random.normal((size, n, 1, n), dtype=dtype))
            # The nearest orthogonal matrix still has the same pattern.
            _, u, v = tf.linalg.svd(matrix)
            blocks = tf.reshape(tf.matmul(u, v, transpose_b=True), (n, size, n, size))
            parts.append(tf.transpose(blocks[:, 0], (2, 0, 1)))  # Row of the real part.
        return tf.stack(parts, axis=2)


@keras.utils.register_keras_serializable()
class QuaternionLSTM(keras.layers.Layer):
    """LSTM over sequences of quaternions; returns the last state.

    Args:
        units: Number of quaternions in the state (four numbers each).

    Input shape ``(batch, steps, 4 * n)``: n quaternions per step, each as four
    neighbouring columns.  Output shape ``(batch, 4 * units)``.
    """

    parts = 4

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        if input_shape[-1] % self.parts:
            raise ValueError(f"Inputs must come in groups of {self.parts}, got {input_shape[-1]} columns.")
        self.kernel = self.add_weight(
            name="kernel", shape=(self.parts, input_shape[-1] // self.parts, GATES, self.units),
            initializer=QuaternionGlorot(),
        )
        self.recurrent_kernel = self.add_weight(
            name="recurrent_kernel", shape=(self.parts, self.units, GATES, self.units),
            initializer=QuaternionOrthogonal(),
        )
        self.bias = self.add_weight(
            name="bias", shape=(GATES, self.parts * self.units),
            # Start by remembering, as Keras' LSTM does.
            initializer=lambda shape, dtype=None: tf.one_hot(
                tf.ones(shape[1], tf.int32), shape[0], axis=0, dtype=dtype),
        )
        super().build(input_shape)

    def call(self, inputs):
        recurrent = to_real_matrix(tf.convert_to_tensor(self.recurrent_kernel))
        # The input's share of every gate, for all steps at once.
        from_input = tf.tensordot(inputs, to_real_matrix(tf.convert_to_tensor(self.kernel)), 1)
        from_input += tf.reshape(self.bias, (-1,))
        state = memory = tf.zeros((tf.shape(inputs)[0], self.parts * self.units), inputs.dtype)
        for step in tf.unstack(from_input, num=inputs.shape[1], axis=1):
            i, f, c, o = tf.split(step + tf.matmul(state, recurrent), GATES, axis=1)
            memory = tf.sigmoid(f) * memory + tf.sigmoid(i) * tf.tanh(c)
            state = tf.sigmoid(o) * tf.tanh(memory)
        return state

    def compute_output_shape(self, input_shape):
        return (input_shape[0], self.parts * self.units)

    def get_config(self):
        return {**super().get_config(), "units": self.units}


@keras.utils.register_keras_serializable()
class BiquaternionLSTM(QuaternionLSTM):
    """The same over biquaternions: eight columns each, and eight numbers per unit."""

    parts = 8
