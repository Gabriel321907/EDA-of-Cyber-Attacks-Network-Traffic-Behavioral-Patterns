# FILE: src/ann/mlp.py
"""ANN model implementations for the tabular classifier.

Provides two interchangeable ANN variants, both wrapped by the same
:class:`ANNModel` interface so the trainer, tuner, evaluator, and
serving code do not need to branch:

* :class:`SklearnMLP` — :class:`sklearn.neural_network.MLPClassifier`
  with early stopping, adaptive learning rate, and joblib persistence.
* :class:`KerasMLP` — a small Keras ``Sequential`` MLP with BatchNorm,
  dropout, Adam, and callbacks.

Both expose ``fit(X, y, classes)``, ``predict_proba(X)``, ``predict(X)``,
``save(path)``, ``load(path)`` and ``state_summary()``. Persistence is
handled inside each subclass so callers do not need to know which
backend is behind the interface.

Synopsis objective served: §4.7 ANN (sklearn MLP + Keras MLP); dashboard
page 07.

Side effects: none unless :meth:`ANNModel.save` is called.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("ann.mlp")


# --------------------------------------------------------------------------- #
# Configs
# --------------------------------------------------------------------------- #
@dataclass
class SklearnMLPConfig:
    """Configuration for :class:`SklearnMLP`.

    Attributes:
        hidden_layer_sizes: Tuple of hidden layer sizes.
        activation: Activation (``"relu"`` by default).
        solver: Optimiser.
        alpha: L2 regularisation strength.
        learning_rate: Learning-rate schedule.
        learning_rate_init: Initial learning rate.
        max_iter: Maximum epochs.
        early_stopping: Whether to use Keras-like early stopping.
        validation_fraction: Fraction reserved for early stopping.
        n_iter_no_change: Patience for early stopping.
        random_state: Seed.
    """

    hidden_layer_sizes: tuple[int, ...] = (128, 64)
    activation: str = "relu"
    solver: str = "adam"
    alpha: float = 1.0e-4
    learning_rate: str = "adaptive"
    learning_rate_init: float = 1.0e-3
    max_iter: int = 500
    early_stopping: bool = True
    validation_fraction: float = 0.1
    n_iter_no_change: int = 10
    random_state: int = 1337

    @classmethod
    def from_config(cls, config: dict | None = None) -> "SklearnMLPConfig":
        """Build from the project YAML.

        Args:
            config: Optional preloaded config.

        Returns:
            Populated :class:`SklearnMLPConfig`.
        """
        from src.utils.io import load_config

        raw = config if config is not None else load_config()
        block = (raw.get("ann", {}) or {}).get("sklearn_mlp", {}) or {}
        hidden = tuple(block.get("hidden_layer_sizes", (128, 64)))
        return cls(
            hidden_layer_sizes=hidden,
            activation=str(block.get("activation", "relu")),
            solver=str(block.get("solver", "adam")),
            alpha=float(block.get("alpha", 1.0e-4)),
            learning_rate=str(block.get("learning_rate", "adaptive")),
            learning_rate_init=float(block.get("learning_rate_init", 1.0e-3)),
            max_iter=int(block.get("max_iter", 500)),
            early_stopping=bool(block.get("early_stopping", True)),
            validation_fraction=float(block.get("validation_fraction", 0.1)),
            n_iter_no_change=int(block.get("n_iter_no_change", 10)),
            random_state=int((raw.get("seed", {}) or {}).get("random_state", 1337)),
        )


@dataclass
class KerasMLPConfig:
    """Configuration for :class:`KerasMLP`.

    Attributes:
        hidden: Tuple of hidden layer sizes.
        activation: Activation for all hidden layers.
        dropout: Dropout rate after each hidden layer.
        use_batch_norm: Insert BatchNorm.
        learning_rate: Adam learning rate.
        batch_size: Training batch size.
        epochs: Max training epochs.
        early_stopping_patience: Early stopping patience.
        random_state: Seed.
    """

    hidden: tuple[int, ...] = (256, 128, 64)
    activation: str = "relu"
    dropout: float = 0.3
    use_batch_norm: bool = True
    learning_rate: float = 1.0e-3
    batch_size: int = 512
    epochs: int = 40
    early_stopping_patience: int = 5
    random_state: int = 1337

    @classmethod
    def from_config(cls, config: dict | None = None) -> "KerasMLPConfig":
        """Build from the project YAML.

        Args:
            config: Optional preloaded config.

        Returns:
            Populated :class:`KerasMLPConfig`.
        """
        from src.utils.io import load_config

        raw = config if config is not None else load_config()
        block = (raw.get("ann", {}) or {}).get("keras_mlp", {}) or {}
        hidden = tuple(block.get("hidden", (256, 128, 64)))
        return cls(
            hidden=hidden,
            activation=str(block.get("activation", "relu")),
            dropout=float(block.get("dropout", 0.3)),
            use_batch_norm=bool(block.get("batch_norm", True)),
            learning_rate=float(block.get("learning_rate", 1.0e-3)),
            batch_size=int(block.get("batch_size", 512)),
            epochs=int(block.get("epochs", 40)),
            early_stopping_patience=int(
                ((block.get("early_stopping", {}) or {}).get("patience", 5))
            ),
            random_state=int((raw.get("seed", {}) or {}).get("random_state", 1337)),
        )


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ANNTrainingHistory:
    """Common history shape for both ANN backends.

    Attributes:
        loss: Training loss per epoch.
        val_loss: Validation loss per epoch (if any).
        accuracy: Training accuracy per epoch.
        val_accuracy: Validation accuracy per epoch (if any).
        extra: Any additional metrics emitted by the backend.
    """

    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)
    val_accuracy: list[float] = field(default_factory=list)
    extra: dict[str, list[float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all history arrays.
        """
        return {
            "loss": list(self.loss),
            "val_loss": list(self.val_loss),
            "accuracy": list(self.accuracy),
            "val_accuracy": list(self.val_accuracy),
            "extra": {k: list(v) for k, v in self.extra.items()},
        }


# --------------------------------------------------------------------------- #
# Base class
# --------------------------------------------------------------------------- #
class ANNModel:
    """Abstract base class for both ANN backends.

    Subclasses must implement :meth:`fit`, :meth:`predict_proba`,
    :meth:`save` and :meth:`load`. A concrete :meth:`predict` is provided
    in terms of :meth:`predict_proba`.
    """

    classes: list[str] = []
    n_features: int = 0
    history: ANNTrainingHistory = ANNTrainingHistory()
    fitted: bool = False

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return predicted class labels for ``X``.

        Args:
            X: ``(n_rows, n_features)`` feature matrix.

        Returns:
            Array of class-label strings.
        """
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return np.array([self.classes[int(i)] for i in indices], dtype=object)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:  # pragma: no cover - abstract
        """Return class probabilities for ``X`` (implemented by subclass).

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows, n_classes)`` matrix.
        """
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "ANNModel":  # pragma: no cover
        """Fit the model (implemented by subclass).

        Args:
            X: Feature matrix.
            y: Label vector.

        Returns:
            ``self``.
        """
        raise NotImplementedError

    def save(self, path: Path) -> Path:  # pragma: no cover - abstract
        """Persist the model to ``path`` (implemented by subclass).

        Args:
            path: Destination path.

        Returns:
            The destination path.
        """
        raise NotImplementedError

    def state_summary(self) -> dict[str, Any]:
        """Return a compact summary of the fitted state.

        Returns:
            Dict with the class list, feature count and history.
        """
        return {
            "classes": list(self.classes),
            "n_features": int(self.n_features),
            "fitted": bool(self.fitted),
            "history": self.history.as_dict(),
        }


# --------------------------------------------------------------------------- #
# Sklearn backend
# --------------------------------------------------------------------------- #
class SklearnMLP(ANNModel):
    """sklearn :class:`MLPClassifier` wrapped as an :class:`ANNModel`.

    Attributes:
        config: :class:`SklearnMLPConfig`.
        estimator: Fitted :class:`MLPClassifier`.
    """

    def __init__(self, config: SklearnMLPConfig | None = None) -> None:
        self.config: SklearnMLPConfig = config or SklearnMLPConfig.from_config()
        self.estimator = None
        self.classes: list[str] = []
        self.n_features: int = 0
        self.history: ANNTrainingHistory = ANNTrainingHistory()
        self.fitted: bool = False

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "SklearnMLP":
        """Fit the sklearn MLP.

        Args:
            X: ``(n_rows, n_features)`` matrix.
            y: Label vector.

        Returns:
            ``self`` (fitted).

        Raises:
            ModelError: If fitting fails.
        """
        from sklearn.neural_network import MLPClassifier

        arr = np.asarray(X, dtype="float32")
        labels = np.asarray(list(y), dtype=object)
        if arr.ndim != 2 or arr.shape[0] != labels.shape[0]:
            raise ModelError("X and y shapes disagree")
        classes = sorted({str(v) for v in labels.tolist()})
        if len(classes) < 2:
            raise ModelError("need at least 2 classes")

        try:
            estimator = MLPClassifier(
                hidden_layer_sizes=tuple(self.config.hidden_layer_sizes),
                activation=self.config.activation,
                solver=self.config.solver,
                alpha=self.config.alpha,
                learning_rate=self.config.learning_rate,
                learning_rate_init=self.config.learning_rate_init,
                max_iter=self.config.max_iter,
                early_stopping=self.config.early_stopping,
                validation_fraction=self.config.validation_fraction,
                n_iter_no_change=self.config.n_iter_no_change,
                random_state=self.config.random_state,
            )
            estimator.fit(arr, labels.astype(str))
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"sklearn MLP fit failed: {exc}") from exc
        self.estimator = estimator
        self.classes = [str(c) for c in estimator.classes_]
        self.n_features = int(arr.shape[1])
        self.history = ANNTrainingHistory(
            loss=[float(v) for v in estimator.loss_curve_],
        )
        self.fitted = True
        _LOG.info(
            "sklearn MLP fitted",
            extra={"n_rows": int(arr.shape[0]), "n_features": self.n_features},
        )
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows, n_classes)`` matrix.

        Raises:
            ModelError: If the model is not fitted.
        """
        if self.estimator is None:
            raise ModelError("sklearn MLP is not fitted")
        return self.estimator.predict_proba(np.asarray(X, dtype="float32"))

    def save(self, path: Path) -> Path:
        """Save the fitted model via joblib.

        Args:
            path: Destination ``.joblib`` path.

        Returns:
            The same path.

        Raises:
            ModelError: If not fitted or the write fails.
        """
        if not self.fitted:
            raise ModelError("cannot save unfitted sklearn MLP")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(self, path, compress=3)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed saving sklearn MLP: {exc}") from exc
        return path

    @classmethod
    def load(cls, path: Path) -> "SklearnMLP":
        """Load a fitted sklearn MLP.

        Args:
            path: Source path.

        Returns:
            Fitted :class:`SklearnMLP`.

        Raises:
            ModelError: If the file is missing or malformed.
        """
        if not path.exists():
            raise ModelError(f"sklearn MLP not found: {rel(path)}")
        try:
            obj = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed loading sklearn MLP: {exc}") from exc
        if not isinstance(obj, SklearnMLP):
            raise ModelError(f"unexpected object in {rel(path)}: {type(obj).__name__}")
        return obj


# --------------------------------------------------------------------------- #
# Keras backend
# --------------------------------------------------------------------------- #
class KerasMLP(ANNModel):
    """Small Keras MLP wrapped as an :class:`ANNModel`.

    Attributes:
        config: :class:`KerasMLPConfig`.
        model: The compiled Keras model (``None`` until built).
    """

    def __init__(self, config: KerasMLPConfig | None = None) -> None:
        self.config: KerasMLPConfig = config or KerasMLPConfig.from_config()
        self.model = None
        self.classes: list[str] = []
        self.n_features: int = 0
        self.history: ANNTrainingHistory = ANNTrainingHistory()
        self.fitted: bool = False

    def _build(self, n_features: int, n_classes: int) -> None:
        """Build the Keras MLP for the given dimensions.

        Args:
            n_features: Input dimension.
            n_classes: Output dimension.

        Raises:
            ModelError: If TensorFlow is unavailable.
        """
        tf = _import_tensorflow()
        inputs = tf.keras.Input(shape=(n_features,), name="features")
        x = inputs
        for i, units in enumerate(self.config.hidden):
            x = tf.keras.layers.Dense(units, activation=self.config.activation,
                                      name=f"dense_{i}")(x)
            if self.config.use_batch_norm:
                x = tf.keras.layers.BatchNormalization(name=f"bn_{i}")(x)
            x = tf.keras.layers.Dropout(self.config.dropout, name=f"drop_{i}")(x)
        outputs = tf.keras.layers.Dense(n_classes, activation="softmax",
                                        name="logits")(x)
        model = tf.keras.Model(inputs=inputs, outputs=outputs, name="keras_mlp")
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        self.model = model

    def fit(self, X: np.ndarray, y: Sequence[str]) -> "KerasMLP":
        """Fit the Keras MLP.

        Args:
            X: Feature matrix.
            y: Label vector.

        Returns:
            ``self`` (fitted).

        Raises:
            ModelError: If fitting fails.
        """
        arr = np.asarray(X, dtype="float32")
        labels = np.asarray(list(y), dtype=object)
        if arr.ndim != 2 or arr.shape[0] != labels.shape[0]:
            raise ModelError("X and y shapes disagree")
        classes = sorted({str(v) for v in labels.tolist()})
        if len(classes) < 2:
            raise ModelError("need at least 2 classes")
        class_to_idx = {c: i for i, c in enumerate(classes)}
        y_idx = np.array([class_to_idx[str(v)] for v in labels], dtype="int64")

        self._build(n_features=int(arr.shape[1]), n_classes=len(classes))
        tf = _import_tensorflow()
        try:
            history = self.model.fit(
                arr, y_idx,
                epochs=self.config.epochs,
                batch_size=self.config.batch_size,
                validation_split=0.1,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(
                        monitor="val_accuracy",
                        patience=self.config.early_stopping_patience,
                        restore_best_weights=True,
                    ),
                ],
                verbose=2,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"Keras MLP fit failed: {exc}") from exc
        self.classes = classes
        self.n_features = int(arr.shape[1])
        self.history = ANNTrainingHistory(
            loss=[float(v) for v in history.history.get("loss", [])],
            val_loss=[float(v) for v in history.history.get("val_loss", [])],
            accuracy=[float(v) for v in history.history.get("accuracy", [])],
            val_accuracy=[float(v) for v in history.history.get("val_accuracy", [])],
        )
        self.fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows, n_classes)`` matrix.

        Raises:
            ModelError: If the model is not built.
        """
        if self.model is None:
            raise ModelError("Keras MLP is not built")
        return np.asarray(self.model.predict(np.asarray(X, dtype="float32"), verbose=0))

    def save(self, directory: Path) -> Path:
        """Persist weights, config and class list.

        Args:
            directory: Destination directory.

        Returns:
            The destination directory.

        Raises:
            ModelError: If the model is not built.

        Side effects:
            Writes ``model.weights.h5`` and ``meta.json`` under
            ``directory``.
        """
        if self.model is None:
            raise ModelError("cannot save unbuilt Keras MLP")
        directory.mkdir(parents=True, exist_ok=True)
        try:
            self.model.save_weights(str(directory / "model.weights.h5"))
            (directory / "meta.json").write_text(
                json.dumps(
                    {
                        "config": asdict(self.config),
                        "classes": list(self.classes),
                        "n_features": int(self.n_features),
                    },
                    indent=2,
                    default=str,
                ),
                encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed saving Keras MLP: {exc}") from exc
        return directory

    @classmethod
    def load(cls, directory: Path) -> "KerasMLP":
        """Load a saved Keras MLP.

        Args:
            directory: Source directory written by :meth:`save`.

        Returns:
            Fitted :class:`KerasMLP`.

        Raises:
            ModelError: If files are missing or loading fails.
        """
        meta_path = directory / "meta.json"
        weights_path = directory / "model.weights.h5"
        for path in (meta_path, weights_path):
            if not path.exists():
                raise ModelError(f"Keras MLP artifact missing: {rel(path)}")
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            cfg = payload["config"]
            if "hidden" in cfg:
                cfg["hidden"] = tuple(cfg["hidden"])
            config = KerasMLPConfig(**cfg)
            classes = list(payload["classes"])
            n_features = int(payload["n_features"])
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ModelError(f"invalid Keras MLP metadata: {exc}") from exc
        instance = cls(config=config)
        instance._build(n_features=n_features, n_classes=len(classes))
        try:
            instance.model.load_weights(str(weights_path))
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed loading Keras MLP weights: {exc}") from exc
        instance.classes = classes
        instance.n_features = n_features
        instance.fitted = True
        return instance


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
            "TensorFlow is required for the Keras MLP; install tensorflow>=2.15"
        ) from exc
    return tf


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #
def build_ann(backend: str,
              sklearn_config: SklearnMLPConfig | None = None,
              keras_config: KerasMLPConfig | None = None) -> ANNModel:
    """Build an ANN by backend identifier.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        sklearn_config: Optional config for the sklearn backend.
        keras_config: Optional config for the Keras backend.

    Returns:
        A new :class:`ANNModel` instance.

    Raises:
        ModelError: If ``backend`` is unknown.
    """
    if backend == "sklearn":
        return SklearnMLP(config=sklearn_config)
    if backend == "keras":
        return KerasMLP(config=keras_config)
    raise ModelError(f"unknown ANN backend {backend!r}; expected 'sklearn' or 'keras'")