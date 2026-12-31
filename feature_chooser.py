"""
A model that learns which four values to feed a quaternion LSTM.

It has four slots.  Each slot starts as a blend of every value on offer and is
gradually forced to settle on a single one, while the quaternion LSTM behind it
learns to use them.  Later slots can't take what earlier ones have taken.  This
is the selection layer of concrete autoencoders (Balin et al., 2019).
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras

import config
from quaternion_lstm import QuaternionLSTM

SLOTS = 4
CHOOSING_EPOCHS = 30
WARM, COLD = 5.0, 0.1  # Temperature: high blends, low picks one.
SPEED = 10.0           # Preferences learn this much faster than the other weights.


class Chooser(keras.layers.Layer):
    """Turns ``(batch, steps, values)`` into ``(batch, steps, 4)``."""

    def build(self, input_shape):
        self.preference = self.add_weight(
            name="preference", shape=(SLOTS, input_shape[-1]), initializer="zeros")
        self.temperature = self.add_weight(
            name="temperature", shape=(), initializer=keras.initializers.Constant(WARM), trainable=False)
        super().build(input_shape)

    def call(self, inputs):
        # Random nudges, so that close contenders all get tried.
        shape = (tf.shape(inputs)[0], SLOTS, inputs.shape[-1])
        nudge = -tf.math.log(-tf.math.log(tf.random.uniform(shape, 1e-6, 1 - 1e-6)))
        scores = SPEED * self.preference + nudge
        taken = tf.zeros((shape[0], shape[2]))
        blends = []
        for slot in range(SLOTS):
            free = tf.math.log(tf.clip_by_value(1 - taken, 1e-6, 1.0))
            blend = tf.nn.softmax((scores[:, slot] + free) / self.temperature)
            taken += blend
            blends.append(blend)
        return tf.einsum("bsv,btv->bts", tf.stack(blends, axis=1), inputs)

    def choice(self) -> list[int]:
        """The value each slot prefers, without repeats."""
        preference, picks = self.preference.numpy().copy(), []
        for slot in range(SLOTS):
            picks.append(int(preference[slot].argmax()))
            preference[:, picks[-1]] = -np.inf
        return picks


class _Cool(keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        share = epoch / max(self.params["epochs"] - 1, 1)
        self.model.layers[0].temperature.assign(WARM * (COLD / WARM) ** share)


def choose(windows: np.ndarray, target: np.ndarray, binary: bool, units: int) -> list[int]:
    """Columns of *windows* (samples, steps, values) that best predict *target*."""
    model = keras.Sequential([
        keras.layers.Input(windows.shape[1:]),
        Chooser(),
        QuaternionLSTM(units),
        keras.layers.Dropout(config.DROPOUT_RATE),
        keras.layers.Dense(1, kernel_initializer="zeros"),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(config.LEARNING_RATE),
        loss=keras.losses.BinaryCrossentropy(from_logits=True) if binary else "mse", jit_compile=False)
    model.fit(windows, target, epochs=CHOOSING_EPOCHS, batch_size=config.BATCH_SIZE,
              callbacks=[_Cool()], verbose=0)
    return model.layers[0].choice()
