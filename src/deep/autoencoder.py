# FILE: src/deep/autoencoder.py
"""Symmetric autoencoder for unsupervised anomaly detection.

The autoencoder is trained **only** on benign traffic (synopsis §4.6), so
its reconstruction error becomes a proxy for "how unusual is this flow?".
At inference time:

* benign traffic reconstructs well (low error),
* attack traffic reconstructs badly (high error),
* a threshold at the benign p99.5 error marks anomalies.

Both the autoencoder weights *and* the fitted error distribution are
persisted, so serving-time scoring is a single forward pass + a
threshold lookup.

The model is symmetric (encoder = mirror of decoder), trained with MSE,
and stores its reconstruction-error percentiles from training so
:meth:`Autoencoder.score` and :meth:`Autoencoder.flag` are both
self-contained.

Synopsis objective served: §4.6 Deep (autoencoder).

Side effects: none unless :meth:`Autoencoder.save` is called.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("deep.autoencoder")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class AutoencoderConfig:
    """Configuration for :class:`Autoencoder`.

    Attributes:
        input_dim: Input feature dimension.
        encoder_layers: Hidden sizes of the encoder (symmetric decoder
            mirrors these).
        latent_dim: Bottleneck size.
        activation: Activation used inside the encoder/decoder.
        dropout: Dropout rate after each hidden layer.
        use_batch_norm: Whether to insert BatchNorm.
        learning_rate: Adam learning rate.
        loss: Reconstruction loss (``"mse"``).
        batch_size: Training batch size.
        epochs: Max training epochs.
        threshold_percentile: Percentile of benign error used as the
            anomaly cutoff (e.g. ``99.5``).
    """

    input_dim: int = 40
    encoder_layers: tuple[int, ...] = (64, 32)
    latent_dim: int = 8
    activation: str = "relu"
    dropout: float = 0.1
    use_batch_norm: bool = True
    learning_rate: float = 1.0e-3
    loss: str = "mse"
    batch_size: int = 512
    epochs: int = 25
    threshold_percentile: float = 99.5

    @classmethod
    def from_config(cls, config: dict | None = None) -> "AutoencoderConfig":
        """Build a config from the project YAML.

        Args:
            config: Optional preloaded config dict.

        Returns:
            Populated :class:`AutoencoderConfig`.
        """
        from src.utils.io import load_config

        raw = config if config is not None else load_config()
        block = (raw.get("deep", {}) or {}).get("autoencoder", {}) or {}
        encoder_layers = tuple(block.get("encoder_layers", (64, 32)))
        return cls(
            input_dim=int(block.get("input_dim", 40)),
            encoder_layers=encoder_layers,
            latent_dim=int(block.get("latent_dim", 8)),
            dropout=float(block.get("dropout", 0.1)),
            use_batch_norm=bool(block.get("batch_norm", True)),
            learning_rate=float(block.get("learning_rate", 1.0e-3)),
            loss=str(block.get("loss", "mse")),
            batch_size=int(block.get("batch_size", 512)),
            epochs=int(block.get("epochs", 25)),
            threshold_percentile=float(block.get("threshold_percentile", 99.5)),
        )


# --------------------------------------------------------------------------- #
# Fitted error distribution
# --------------------------------------------------------------------------- #
@dataclass
class ErrorDistribution:
    """Benign reconstruction-error distribution.

    Attributes:
        median: Benign reconstruction error median.
        p50: Alias of ``median``.
        p95: Benign 95th-percentile error.
        p99: Benign 99th-percentile error.
        p99_5: Benign 99.5th-percentile error (default anomaly cutoff).
        max: Benign maximum error.
        threshold: Fitted cutoff (``p99_5`` by default).
        threshold_percentile: Percentile used to compute ``threshold``.
    """

    median: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    p99_5: float = 0.0
    max: float = 0.0
    threshold: float = 0.0
    threshold_percentile: float = 99.5

    def as_dict(self) -> dict[str, float]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all percentiles and the threshold.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Autoencoder
# --------------------------------------------------------------------------- #
class Autoencoder:
    """Symmetric autoencoder trained on benign traffic only.

    Attributes:
        config: :class:`AutoencoderConfig`.
        model: Underlying ``tf.keras.Model`` (``None`` until built).
        error_distribution: Fitted :class:`ErrorDistribution` (``None``
            until :meth:`fit_threshold`).
        history: Training history dict.
    """

    def __init__(self, config: AutoencoderConfig | None = None) -> None:
        self.config: AutoencoderConfig = config or AutoencoderConfig.from_config()
        self.model: Any | None = None
        self.error_distribution: ErrorDistribution | None = None
        self.history: dict[str, list[float]] = {}

    # ------------------------------------------------------------------ #
    # Build / compile
    # ------------------------------------------------------------------ #
    def build(self) -> "Autoencoder":
        """Build the encoder + decoder graph.

        Returns:
            ``self`` (built).

        Raises:
            ModelError: If TensorFlow is unavailable or construction fails.
        """
        tf = _import_tensorflow()
        if self.config.input_dim < 1:
            raise ModelError("input_dim must be >= 1")
        if self.config.latent_dim < 1:
            raise ModelError("latent_dim must be >= 1")
        try:
            inputs = tf.keras.Input(shape=(self.config.input_dim,), name="flow")
            x = inputs
            for i, units in enumerate(self.config.encoder_layers):
                x = tf.keras.layers.Dense(units, activation=self.config.activation,
                                          name=f"enc_dense_{i}")(x)
                if self.config.use_batch_norm:
                    x = tf.keras.layers.BatchNormalization(name=f"enc_bn_{i}")(x)
                x = tf.keras.layers.Dropout(self.config.dropout,
                                            name=f"enc_drop_{i}")(x)
            latent = tf.keras.layers.Dense(self.config.latent_dim, activation="linear",
                                           name="latent")(x)
            y = latent
            for i, units in enumerate(reversed(self.config.encoder_layers)):
                y = tf.keras.layers.Dense(units, activation=self.config.activation,
                                          name=f"dec_dense_{i}")(y)
                if self.config.use_batch_norm:
                    y = tf.keras.layers.BatchNormalization(name=f"dec_bn_{i}")(y)
                y = tf.keras.layers.Dropout(self.config.dropout,
                                            name=f"dec_drop_{i}")(y)
            outputs = tf.keras.layers.Dense(self.config.input_dim, activation="linear",
                                            name="reconstruction")(y)
            self.model = tf.keras.Model(inputs=inputs, outputs=outputs,
                                        name="benign_autoencoder")
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed building autoencoder: {exc}") from exc
        return self

    def compile(self) -> "Autoencoder":
        """Compile the model with MSE loss and Adam optimizer.

        Returns:
            ``self`` (compiled).

        Raises:
            ModelError: If the model has not been built.
        """
        if self.model is None:
            raise ModelError("model is not built; call build() first")
        tf = _import_tensorflow()
        try:
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.config.learning_rate),
                loss=self.config.loss,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed compiling autoencoder: {exc}") from exc
        return self

    # ------------------------------------------------------------------ #
    # Fit
    # ------------------------------------------------------------------ #
    def fit(self,
            train_ds: Any,
            val_ds: Any | None = None,
            epochs: int | None = None,
            callbacks: list[Any] | None = None,
            verbose: int = 2) -> dict[str, list[float]]:
        """Train on a benign-only dataset.

        Args:
            train_ds: ``tf.data.Dataset`` of feature matrices (no labels).
            val_ds: Optional validation dataset (also feature matrices).
            epochs: Max epochs. Defaults to ``config.epochs``.
            callbacks: Optional Keras callbacks.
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
                epochs=int(epochs or self.config.epochs),
                callbacks=callbacks or [],
                verbose=verbose,
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"autoencoder training failed: {exc}") from exc
        self.history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
        return self.history

    # ------------------------------------------------------------------ #
    # Threshold fitting
    # ------------------------------------------------------------------ #
    def fit_threshold(self, benign_X: np.ndarray) -> ErrorDistribution:
        """Compute the benign error distribution + anomaly cutoff.

        Args:
            benign_X: ``(n_rows, input_dim)`` benign feature matrix.

        Returns:
            The populated :class:`ErrorDistribution`.

        Raises:
            ModelError: If the model is not built or the input is empty.
        """
        if self.model is None:
            raise ModelError("model is not built")
        if benign_X.ndim != 2 or benign_X.shape[0] == 0:
            raise ModelError("benign_X must be a non-empty 2-D matrix")
        if benign_X.shape[1] != self.config.input_dim:
            raise ModelError(
                f"expected {self.config.input_dim} features; got {benign_X.shape[1]}"
            )
        reconstruction = self.model.predict(benign_X.astype("float32"), verbose=0)
        errors = np.mean((reconstruction - benign_X) ** 2, axis=1)
        percentiles = {
            "median": float(np.percentile(errors, 50)),
            "p50": float(np.percentile(errors, 50)),
            "p95": float(np.percentile(errors, 95)),
            "p99": float(np.percentile(errors, 99)),
            "p99_5": float(np.percentile(errors, 99.5)),
            "max": float(errors.max()),
        }
        threshold = float(np.percentile(errors, self.config.threshold_percentile))
        self.error_distribution = ErrorDistribution(
            **percentiles,
            threshold=threshold,
            threshold_percentile=self.config.threshold_percentile,
        )
        _LOG.info(
            "autoencoder threshold fitted",
            extra={
                "n_rows": int(benign_X.shape[0]),
                "threshold": threshold,
                "percentile": self.config.threshold_percentile,
            },
        )
        return self.error_distribution

    # ------------------------------------------------------------------ #
    # Scoring
    # ------------------------------------------------------------------ #
    def reconstruction_error(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Return per-row MSE reconstruction error.

        Args:
            X: ``(n_rows, input_dim)`` feature matrix.
            batch_size: Inference batch size.

        Returns:
            ``(n_rows,)`` array of non-negative float32 errors.

        Raises:
            ModelError: If the model is not built or the input is
                malformed.
        """
        if self.model is None:
            raise ModelError("model is not built")
        if X.ndim != 2 or X.shape[1] != self.config.input_dim:
            raise ModelError(
                f"input must be 2-D with {self.config.input_dim} features; got {X.shape}"
            )
        arr = np.asarray(X, dtype="float32")
        reconstruction = self.model.predict(arr, batch_size=batch_size, verbose=0)
        return np.mean((reconstruction - arr) ** 2, axis=1).astype("float32")

    def score(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Alias for :meth:`reconstruction_error`.

        Args:
            X: Feature matrix.
            batch_size: Batch size.

        Returns:
            Per-row reconstruction error.
        """
        return self.reconstruction_error(X, batch_size=batch_size)

    def flag(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Flag anomalies by the fitted threshold.

        Args:
            X: Feature matrix.
            batch_size: Batch size.

        Returns:
            ``uint8`` array: 1 = anomaly, 0 = normal.

        Raises:
            ModelError: If the threshold has not been fitted.
        """
        if self.error_distribution is None:
            raise ModelError("threshold not fitted; call fit_threshold() first")
        errors = self.reconstruction_error(X, batch_size=batch_size)
        return (errors > self.error_distribution.threshold).astype("uint8")

    def normalised_score(self, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
        """Return errors rescaled to ``[0, 1]`` using the fitted max.

        Args:
            X: Feature matrix.
            batch_size: Batch size.

        Returns:
            ``float32`` array in ``[0, 1]``; values above the fitted max
            are clipped at 1.

        Raises:
            ModelError: If the threshold has not been fitted.
        """
        if self.error_distribution is None:
            raise ModelError("threshold not fitted; call fit_threshold() first")
        errors = self.reconstruction_error(X, batch_size=batch_size)
        ceiling = max(1e-9, float(self.error_distribution.max))
        return np.clip(errors / ceiling, 0.0, 1.0).astype("float32")

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: Path) -> dict[str, Path]:
        """Persist weights + config + error distribution.

        Args:
            directory: Destination directory.

        Returns:
            Mapping with ``weights``, ``config`` and ``distribution``
            paths.

        Raises:
            ModelError: If the model is not built or the write fails.

        Side effects:
            Writes three files under ``directory``.
        """
        if self.model is None:
            raise ModelError("cannot save unbuilt autoencoder")
        directory.mkdir(parents=True, exist_ok=True)
        weights_path = directory / "ae.weights.h5"
        config_path = directory / "config.json"
        dist_path = directory / "distribution.json"
        try:
            self.model.save_weights(str(weights_path))
            config_path.write_text(
                json.dumps(asdict(self.config), indent=2, default=str),
                encoding="utf-8",
            )
            distribution_payload = (
                self.error_distribution.as_dict()
                if self.error_distribution is not None
                else {}
            )
            dist_path.write_text(
                json.dumps(distribution_payload, indent=2), encoding="utf-8",
            )
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed saving autoencoder: {exc}") from exc
        _LOG.info("autoencoder saved", extra={"weights": rel(weights_path)})
        return {"weights": weights_path, "config": config_path, "distribution": dist_path}

    @classmethod
    def load(cls, directory: Path) -> "Autoencoder":
        """Load a saved autoencoder.

        Args:
            directory: Source directory written by :meth:`save`.

        Returns:
            Built + compiled :class:`Autoencoder`, with the error
            distribution restored if present.

        Raises:
            ModelError: If files are missing or loading fails.
        """
        weights_path = directory / "ae.weights.h5"
        config_path = directory / "config.json"
        for path in (weights_path, config_path):
            if not path.exists():
                raise ModelError(f"autoencoder artifact missing: {rel(path)}")
        try:
            cfg_raw = json.loads(config_path.read_text(encoding="utf-8"))
            if "encoder_layers" in cfg_raw:
                cfg_raw["encoder_layers"] = tuple(cfg_raw["encoder_layers"])
            config = AutoencoderConfig(**cfg_raw)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ModelError(f"invalid autoencoder config: {exc}") from exc
        instance = cls(config=config).build()
        try:
            instance.model.load_weights(str(weights_path))
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed loading weights: {exc}") from exc
        instance.compile()
        dist_path = directory / "distribution.json"
        if dist_path.exists():
            try:
                payload = json.loads(dist_path.read_text(encoding="utf-8"))
                if payload:
                    instance.error_distribution = ErrorDistribution(**payload)
            except (json.JSONDecodeError, TypeError) as exc:
                _LOG.warning("could not restore error distribution",
                             extra={"error": str(exc)})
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
            "TensorFlow is required for the autoencoder; install tensorflow>=2.15"
        ) from exc
    return tf