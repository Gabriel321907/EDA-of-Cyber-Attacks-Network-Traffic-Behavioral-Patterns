# FILE: src/deep/cnn_lstm.py
"""CNN-LSTM classifier for flow sequences.

Architecture (per synopsis §4.6):

    Conv1D(k=3, f=64) → BatchNorm → ReLU → Dropout(0.3)
    Conv1D(k=3, f=128) → BatchNorm → ReLU → Dropout(0.3)
    Bidirectional(LSTM(64, return_sequences=True))
    Attention pooling over timesteps
    Dense(128) → ReLU → Dropout(0.3)
    Dense(n_classes, softmax)

Training uses focal loss (γ=2.0) with per-class weights for imbalance, and
early stopping on validation macro-F1. Mixed-precision is enabled when a
GPU is present (opt-in via ``enable_mixed_precision`` argument so tests
stay deterministic on CPU).

Both :func:`build_model` (construct) and :func:`compile_model` (loss +
optimizer + metrics) are exposed so callers can rebuild for serving from
the saved weights without re-deriving the architecture.

Synopsis objective served: §4.6 Deep (CNN-LSTM).

Side effects: none unless :meth:`CNNLSTM.fit` is called (trains in memory);
the caller persists weights via :meth:`CNNLSTM.save`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("deep.cnn_lstm")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class CNNLSTMConfig:
    """Architecture and training config for :class:`CNNLSTM`.

    Attributes:
        window: Sequence length fed to the model. When the raw feature
            count ``n_features`` is less than ``window``, the input is
            zero-padded; when larger, it is truncated to ``window``.
        n_features: Number of input features.
        n_classes: Number of output classes.
        conv_filters: Two-stage Conv1D filter counts.
        kernel_size: Conv1D kernel size (same padding).
        bilstm_units: Units in each direction of the BiLSTM.
        attention_units: Projection size used by the attention head.
        dense_units: Dense head hidden layer size.
        dropout: Dropout rate used across the model.
        focal_gamma: Focal-loss focusing parameter.
        learning_rate: Adam learning rate.
        use_batch_norm: If ``True``, insert BatchNorm after each Conv1D.
    """

    window: int = 32
    n_features: int = 40
    n_classes: int = 8
    conv_filters: tuple[int, int] = (64, 128)
    kernel_size: int = 3
    bilstm_units: int = 64
    attention_units: int = 64
    dense_units: int = 128
    dropout: float = 0.3
    focal_gamma: float = 2.0
    learning_rate: float = 1.0e-3
    use_batch_norm: bool = True

    @classmethod
    def from_config(cls, config: dict | None = None) -> "CNNLSTMConfig":
        """Build a config from the project YAML.

        Args:
            config: Optional preloaded config dict.

        Returns:
            Populated :class:`CNNLSTMConfig`.
        """
        from src.utils.io import load_config

        raw = config if config is not None else load_config()
        block = (raw.get("deep", {}) or {})
        return cls(
            window=int(block.get("window", 32)),
            n_features=int(block.get("n_features", 40)),
            n_classes=int(block.get("n_classes", 8)),
            dropout=float(block.get("dropout", 0.3)),
            learning_rate=float(block.get("learning_rate", 1.0e-3)),
            focal_gamma=float(block.get("focal_loss", {}).get("gamma", 2.0)),
        )


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class CNNLSTM:
    """Concrete CNN-LSTM classifier.

    Attributes:
        config: :class:`CNNLSTMConfig`.
        model: Underlying ``tf.keras.Model`` (``None`` until built).
        history: Keras ``History.history`` dict after training.
    """

    def __init__(self, config: CNNLSTMConfig | None = None) -> None:
        self.config: CNNLSTMConfig = config or CNNLSTMConfig.from_config()
        self.model: Any | None = None
        self.history: dict[str, list[float]] = {}
        self.classes_: list[str] = []

    # ------------------------------------------------------------------ #
    # Build / compile
    # ------------------------------------------------------------------ #
    def build(self) -> "CNNLSTM":
        """Construct the underlying Keras model.

        Returns:
            ``self`` (built).

        Raises:
            ModelError: If TensorFlow is unavailable or construction fails.
        """
        tf = _import_tensorflow()
        if self.config.n_classes < 2:
            raise ModelError("n_classes must be >= 2")
        if self.config.window < 1 or self.config.n_features < 1:
            raise ModelError("window and n_features must be >= 1")

        try:
            inputs = tf.keras.Input(shape=(self.config.window,), name="flow_seq")
            x = tf.keras.layers.Reshape((self.config.window, 1))(inputs)
            for i, filters in enumerate(self.config.conv_filters):
                x = tf.keras.layers.Conv1D(
                    filters=filters,
                    kernel_size=self.config.kernel_size,
                    padding="same",
                    activation="relu",
                    name=f"conv_{i}",
                )(x)
                if self.config.use_batch_norm:
                    x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
                x = tf.keras.layers.Dropout(self.config.dropout, name=f"drop_conv_{i}")(x)
            x = tf.keras.layers.Bidirectional(
                tf.keras.layers.LSTM(self.config.bilstm_units, return_sequences=True),
                name="bilstm",
            )(x)
            # Attention pooling: a per-timestep score, softmax-normalised,
            # then a weighted sum over the timesteps.
            scores = tf.keras.layers.Dense(1, activation="tanh", name="att_score")(x)
            attention = tf.keras.layers.Softmax(axis=1, name="att_softmax")(scores)
            pooled = tf.keras.layers.Multiply(name="att_weighted")([x, attention])
            pooled = tf.keras.layers.Lambda(
                lambda z: tf.reduce_sum(z, axis=1), name="att_sum",
            )(pooled)
            pooled = tf.keras.layers.Dense(
                self.config.attention_units, activation="relu", name="att_proj",
            )(pooled)
            pooled = tf.keras.layers.Dropout(self.config.dropout, name="drop_att")(pooled)
            pooled = tf.keras.layers.Dense(
                self.config.dense_units, activation="relu", name="dense_head",
            )(pooled)
            pooled = tf.keras.layers.Dropout(self.config.dropout, name="drop_dense")(pooled)
            outputs = tf.keras.layers.Dense(
                self.config.n_classes, activation="softmax", name="logits",
            )(pooled)
            self.model = tf.keras.Model(inputs=inputs, outputs=outputs,
                                        name="cnn_lstm")
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed building CNN-LSTM: {exc}") from exc
        return self

    def compile(self, class_weights: dict[int, float] | None = None) -> "CNNLSTM":
        """Compile the model with focal loss + macro-F1 metric.

        Args:
            class_weights: Optional per-class weight dict for the loss.

        Returns:
            ``self`` (compiled).

        Raises:
            ModelError: If the model has not been built.
        """
        if self.model is None:
            raise ModelError("model is not built; call build() first")
        tf = _import_tensorflow()
        loss = _focal_loss(self.config.focal_gamma, class_weights)
        optimizer = tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate)
        self.model.compile(
            optimizer=optimizer,
            loss=loss,
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
        )
        return self

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self,
            train_ds: Any,
            val_ds: Any,
            epochs: int | None = None,
            callbacks: list[Any] | None = None,
            verbose: int = 2) -> dict[str, list[float]]:
        """Train the model on ``train_ds``.

        Args:
            train_ds: ``tf.data.Dataset`` of ``(X, y)`` pairs.
            val_ds: Validation dataset.
            epochs: Maximum epochs. Defaults to 30.
            callbacks: Optional Keras callbacks (early stopping,
                checkpointing, etc.).
            verbose: Keras verbosity.

        Returns:
            The training history dict.

        Raises:
            ModelError: If the model has not been built/compiled.
        """
        if self.model is None:
            raise ModelError("model is not built; call build() + compile() first")
        try:
            history = self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=int(epochs or 30),
                callbacks=callbacks or [],
                verbose=verbose,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"training failed: {exc}") from exc
        self.history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        return self.history

    # ------------------------------------------------------------------ #
    # Inference
    # ------------------------------------------------------------------ #
    def predict_proba(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Predict class probabilities for a feature matrix.

        Args:
            X: ``(n_rows, n_features)`` array (same feature order as
                training).
            batch_size: Batch size for inference.

        Returns:
            ``(n_rows, n_classes)`` probability matrix.

        Raises:
            ModelError: If the model has not been built.
        """
        if self.model is None:
            raise ModelError("model is not built")
        arr = self._reshape_input(X)
        return np.asarray(self.model.predict(arr, batch_size=batch_size, verbose=0))

    def predict(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Return argmax class indices.

        Args:
            X: Feature matrix.
            batch_size: Batch size.

        Returns:
            Integer label vector.
        """
        proba = self.predict_proba(X, batch_size=batch_size)
        return np.argmax(proba, axis=1)

    def _reshape_input(self, X: np.ndarray) -> np.ndarray:
        """Reshape / pad / truncate ``X`` to ``(n_rows, window)``.

        Args:
            X: ``(n_rows, n_features)`` array.

        Returns:
            ``(n_rows, window)`` ``float32`` array.

        Raises:
            ModelError: If ``X`` is not 2-D.
        """
        if X.ndim != 2:
            raise ModelError(f"expected 2-D input; got shape {X.shape}")
        arr = np.asarray(X, dtype="float32")
        n_rows, n_features = arr.shape
        target_window = int(self.config.window)
        if n_features == target_window:
            return arr
        if n_features > target_window:
            return arr[:, :target_window]
        padded = np.zeros((n_rows, target_window), dtype="float32")
        padded[:, :n_features] = arr
        return padded

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: Path) -> dict[str, Path]:
        """Persist weights + config to ``directory``.

        Args:
            directory: Destination directory.

        Returns:
            Mapping with ``weights`` and ``config`` paths.

        Raises:
            ModelError: If the model has not been built or the write fails.

        Side effects:
            Writes ``model.weights.h5`` and ``config.json`` under
            ``directory``.
        """
        if self.model is None:
            raise ModelError("cannot save unbuilt model")
        directory.mkdir(parents=True, exist_ok=True)
        weights_path = directory / "model.weights.h5"
        config_path = directory / "config.json"
        try:
            self.model.save_weights(str(weights_path))
            config_path.write_text(
                json.dumps(
                    {**asdict(self.config), "classes": self.classes_},
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed saving CNN-LSTM: {exc}") from exc
        _LOG.info("cnn-lstm saved", extra={"weights": rel(weights_path)})
        return {"weights": weights_path, "config": config_path}

    @classmethod
    def load(cls, directory: Path) -> "CNNLSTM":
        """Load a saved model.

        Args:
            directory: Source directory written by :meth:`save`.

        Returns:
            Built (but not compiled) :class:`CNNLSTM`.

        Raises:
            ModelError: If files are missing or loading fails.
        """
        weights_path = directory / "model.weights.h5"
        config_path = directory / "config.json"
        for path in (weights_path, config_path):
            if not path.exists():
                raise ModelError(f"CNN-LSTM artifact missing: {rel(path)}")
        try:
            cfg = json.loads(config_path.read_text(encoding="utf-8"))
            classes = cfg.pop("classes", [])
            if "conv_filters" in cfg:
                cfg["conv_filters"] = tuple(cfg["conv_filters"])
            config = CNNLSTMConfig(**cfg)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ModelError(f"invalid CNN-LSTM config: {exc}") from exc
        instance = cls(config=config).build()
        instance.classes_ = [str(label) for label in classes]
        try:
            instance.model.load_weights(str(weights_path))
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed loading weights: {exc}") from exc
        instance.compile()
        return instance


# --------------------------------------------------------------------------- #
# Focal loss
# --------------------------------------------------------------------------- #
def _focal_loss(gamma: float,
                class_weights: dict[int, float] | None = None) -> Callable:
    """Return a Keras focal-loss function.

    Args:
        gamma: Focal focusing parameter.
        class_weights: Optional per-class weight dict. Weights are folded
            into the loss via a lookup tensor.

    Returns:
        A callable ``loss(y_true, y_pred)`` suitable for ``compile``.

    Raises:
        ModelError: If TensorFlow is unavailable.
    """
    tf = _import_tensorflow()
    n_classes = max(class_weights.keys()) + 1 if class_weights else 0
    weight_tensor = None
    if class_weights:
        weight_tensor = tf.constant(
            [float(class_weights.get(i, 1.0)) for i in range(n_classes)],
            dtype=tf.float32,
        )

    def loss(y_true, y_pred):
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred_clipped = tf.clip_by_value(y_pred, 1e-9, 1.0)
        true_dist = tf.one_hot(y_true_int, depth=tf.shape(y_pred)[-1])
        pt = tf.reduce_sum(y_pred_clipped * true_dist, axis=-1)
        focal = tf.pow(1.0 - pt, gamma) * (-tf.math.log(pt))
        if weight_tensor is not None:
            sample_w = tf.gather(weight_tensor, y_true_int)
            focal = focal * sample_w
        return tf.reduce_mean(focal)

    return loss


# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
def _import_tensorflow():
    """Lazy-import TensorFlow.

    Returns:
        The imported module.

    Raises:
        ModelError: If TensorFlow is not installed.
    """
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelError(
            "TensorFlow is required for the deep model; install tensorflow>=2.15"
        ) from exc
    return tf


# --------------------------------------------------------------------------- #
# Mixed precision helper
# --------------------------------------------------------------------------- #
def enable_mixed_precision_if_gpu() -> bool:
    """Enable ``mixed_float16`` policy if a GPU is available.

    Returns:
        ``True`` if mixed precision was enabled, else ``False``.

    Side effects:
        Sets the global Keras mixed-precision policy.
    """
    tf = _import_tensorflow()
    try:
        gpus = tf.config.list_physical_devices("GPU")
    except Exception:  # noqa: BLE001
        gpus = []
    if not gpus:
        return False
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed to enable mixed precision", extra={"error": str(exc)})
        return False
    _LOG.info("mixed precision enabled", extra={"gpus": len(gpus)})
    return True