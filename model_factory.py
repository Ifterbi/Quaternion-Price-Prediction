"""
Factory for instantiating the correct model architecture based on configuration.
"""
from typing import Optional
import config
from lstm_model import QuaternionLSTMPredictor
from mtl_model import MultiTaskQuaternionPredictor
from extended_mtl_model import ExtendedMTLPredictor
from sentiment_features import SENTIMENT_FEATURES

LAGGED_CONTEXT_MODEL = "DualStreamQuaternionLSTM"
"""Name of dual-stream LSTMs trained before context was aligned with the price
path.  The inputs look the same, so only the name tells them apart."""


def base_model_name(model) -> str:
    """Return a Keras model's name without the target marker."""
    return model.name.removesuffix(config.MODEL_TARGET_SUFFIX)


def check_model_target(model, label: str) -> None:
    """Raise ValueError if *model* was not trained to predict the next close."""
    if not model.name.endswith(config.MODEL_TARGET_SUFFIX):
        raise ValueError(
            f"'{label}' was trained before the target changed to the next close. "
            "Its output can't be read as a price any more, so please retrain it."
        )
    if base_model_name(model) == LAGGED_CONTEXT_MODEL:
        raise ValueError(
            f"'{label}' was trained on market context that ran a day late. "
            "Please retrain it."
        )


def primary_model_type(model) -> str:
    """Return the ``model_type`` string matching a loaded primary model."""
    return {
        "MTLQuaternionPredictor": "mtl",
        "ExtendedMTLPredictor": "extended_mtl",
    }.get(base_model_name(model), "lstm")


def uses_sentiment(model) -> bool:
    """Whether a loaded primary Keras model expects the daily sentiment features."""
    return (
        len(model.inputs) > 1
        and model.inputs[1].shape[-1] == config.N_CONTEXT_FEATURES + len(SENTIMENT_FEATURES)
    )


def wrap_loaded_model(model, label: str):
    """Wrap a loaded Keras model in its predictor class.

    Returns:
        Tuple ``(predictor, model_type, dual_stream)``.  Pass ``dual_stream``
        to ``prepare_training_data`` so inputs match what the model saw in
        training.

    Raises:
        ValueError: If the model predates the next-close target.
    """
    check_model_target(model, label)
    m_type = primary_model_type(model)
    predictor = build_primary_model(m_type)
    predictor.model = model
    if m_type == "lstm":
        # The file decides, not the current config
        predictor.dual_stream = len(model.inputs) > 1
        return predictor, m_type, predictor.dual_stream
    return predictor, m_type, config.DUAL_STREAM


def build_primary_model(model_type: Optional[str] = None, sentiment: bool = False):
    """
    Polymorphic factory function to build and return the primary predictor.
    If model_type is None, it uses config.MODEL_TYPE.
    With ``sentiment``, the context input also takes the daily sentiment features.
    
    Returns:
        The instantiated and built model predictor.
    """
    m_type = model_type or config.MODEL_TYPE
    n_context = config.N_CONTEXT_FEATURES
    if sentiment:
        if m_type == "mtl" or (m_type == "lstm" and not config.DUAL_STREAM):
            raise ValueError("This model has no context input, so it can't use sentiment.")
        n_context += len(SENTIMENT_FEATURES)
    
    if m_type == "mtl":
        predictor = MultiTaskQuaternionPredictor(
            sequence_length=config.SEQUENCE_LENGTH,
            n_features=config.N_FEATURES,
            lstm_units=config.LSTM_UNITS,
            aux_dense_units=16,
            dropout_rate=config.DROPOUT_RATE,
            learning_rate=config.LEARNING_RATE,
        )
    elif m_type == "extended_mtl":
        predictor = ExtendedMTLPredictor(
            sequence_length=config.SEQUENCE_LENGTH,
            n_features=config.N_FEATURES,
            lstm_units=config.LSTM_UNITS,
            aux_dense_units=16,
            dropout_rate=config.DROPOUT_RATE,
            learning_rate=config.LEARNING_RATE,
            n_context_features=n_context,
        )
    else:
        predictor = QuaternionLSTMPredictor(
            sequence_length=config.SEQUENCE_LENGTH,
            n_features=config.N_FEATURES,
            lstm_units=config.LSTM_UNITS,
            dense_units=config.DENSE_UNITS,
            dropout_rate=config.DROPOUT_RATE,
            learning_rate=config.LEARNING_RATE,
            output_size=config.N_FEATURES,
            dual_stream=config.DUAL_STREAM,
            n_context_features=n_context,
            context_lstm_units=config.CONTEXT_LSTM_UNITS if config.DUAL_STREAM else 32,
            fusion_strategy=config.FUSION_STRATEGY if config.DUAL_STREAM else "film",
            fusion_dense_units=config.FUSION_DENSE_UNITS if config.DUAL_STREAM else 48,
            context_dropout_rate=config.CONTEXT_DROPOUT_RATE if config.DUAL_STREAM else 0.15,
        )
        
    predictor.build_model()
    return predictor
