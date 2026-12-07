# FILE: src/deep/train.py
"""Training pipeline for the deep models (CNN-LSTM + benign autoencoder).

Orchestrates both deep models in one call so the pipeline stage
(``pipelines/06_train_deep.py``) has a single entry point:

1. Build ``tf.data`` datasets for the CNN-LSTM classifier.
2. Enable mixed-precision if a GPU is present (opt-in).
3. Train the CNN-LSTM with focal loss, per-class weights, and early
   stopping on validation macro-F1.
4. Fit the benign autoencoder on the benign subset and calibrate its
   anomaly threshold at the benign p99.5 reconstruction error.
5. Persist both models under
   ``artifacts/models/deep/<model_name>/<version>/``.
6. Write a single ``training_result.json`` summarising every metric.

All randomness is seeded via :func:`src.utils.seed.set_global_seed`. The
function is idempotent given the same inputs and seed.

Synopsis objective served: §4.6 Deep training; user requirement "advanced
features" for the deeplearning model; dashboard page 07.

Side effects: writes the model artifacts and the training result JSON.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.deep.autoencoder import Autoencoder, AutoencoderConfig
from src.deep.callbacks import build_default_callbacks
from src.deep.cnn_lstm import (
    CNNLSTM,
    CNNLSTMConfig,
    enable_mixed_precision_if_gpu,
)
from src.deep.dataset import (
    build_benign_dataset,
    build_classification_datasets,
)
from src.utils.io import write_json
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer
from src.utils.validate import ModelError

_LOG = get_logger("deep.train")

CNN_LSTM_DIR: Path = PATHS.artifacts_models / "deep" / "cnn_lstm"
AUTOENCODER_DIR: Path = PATHS.artifacts_models / "deep" / "autoencoder"
DEFAULT_VERSION: str = "0.1.0"


# --------------------------------------------------------------------------- #
# Result dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class CNNLSTMTrainingResult:
    """Summary of the CNN-LSTM training run.

    Attributes:
        version: Semver of the artifact.
        model_dir: Repo-relative artifact directory.
        n_train: Training rows.
        n_val: Validation rows.
        n_classes: Number of classes.
        classes: Ordered class labels.
        n_features: Feature dimension.
        history: Keras ``History.history`` dict.
        best_val_macro_f1: Best validation macro-F1 observed.
        epochs_trained: Number of epochs actually run.
        class_weights: Per-class weights used by the loss.
        class_distribution: Row count per class in the training split.
        mixed_precision: Whether mixed precision was enabled.
        elapsed_seconds: Wall-clock cost.
        trained_at: ISO-8601 timestamp.
        random_state: Seed used.
    """

    version: str
    model_dir: str
    n_train: int
    n_val: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    n_features: int = 0
    history: dict[str, list[float]] = field(default_factory=dict)
    best_val_macro_f1: float = 0.0
    epochs_trained: int = 0
    class_weights: dict[int, float] = field(default_factory=dict)
    class_distribution: dict[int, int] = field(default_factory=dict)
    mixed_precision: bool = False
    elapsed_seconds: float = 0.0
    trained_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    random_state: int = 1337

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all fields in primitive types.
        """
        return {
            "version": self.version,
            "model_dir": self.model_dir,
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_classes": int(self.n_classes),
            "classes": list(self.classes),
            "n_features": int(self.n_features),
            "history": self.history,
            "best_val_macro_f1": float(self.best_val_macro_f1),
            "epochs_trained": int(self.epochs_trained),
            "class_weights": {str(k): float(v) for k, v in self.class_weights.items()},
            "class_distribution": {str(k): int(v) for k, v in self.class_distribution.items()},
            "mixed_precision": bool(self.mixed_precision),
            "elapsed_seconds": float(self.elapsed_seconds),
            "trained_at": self.trained_at,
            "random_state": int(self.random_state),
        }


@dataclass
class AutoencoderTrainingResult:
    """Summary of the benign autoencoder training run.

    Attributes:
        version: Semver of the artifact.
        model_dir: Repo-relative artifact directory.
        n_benign: Number of benign rows.
        n_features: Feature dimension.
        history: Keras training history dict.
        error_distribution: Fitted :class:`ErrorDistribution` as a dict.
        epochs_trained: Number of epochs actually run.
        elapsed_seconds: Wall-clock cost.
        trained_at: ISO-8601 timestamp.
        random_state: Seed used.
    """

    version: str
    model_dir: str
    n_benign: int
    n_features: int
    history: dict[str, list[float]] = field(default_factory=dict)
    error_distribution: dict[str, float] = field(default_factory=dict)
    epochs_trained: int = 0
    elapsed_seconds: float = 0.0
    trained_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    random_state: int = 1337

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all fields in primitive types.
        """
        return {
            "version": self.version,
            "model_dir": self.model_dir,
            "n_benign": int(self.n_benign),
            "n_features": int(self.n_features),
            "history": self.history,
            "error_distribution": dict(self.error_distribution),
            "epochs_trained": int(self.epochs_trained),
            "elapsed_seconds": float(self.elapsed_seconds),
            "trained_at": self.trained_at,
            "random_state": int(self.random_state),
        }


@dataclass
class DeepTrainingResult:
    """Aggregated result of the deep training pipeline.

    Attributes:
        cnn_lstm: :class:`CNNLSTMTrainingResult`.
        autoencoder: :class:`AutoencoderTrainingResult`.
        report_path: Repo-relative path to the combined JSON.
    """

    cnn_lstm: CNNLSTMTrainingResult
    autoencoder: AutoencoderTrainingResult
    report_path: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of both results.

        Returns:
            Dict with two sub-dicts and the report path.
        """
        return {
            "cnn_lstm": self.cnn_lstm.as_dict(),
            "autoencoder": self.autoencoder.as_dict(),
            "report_path": self.report_path,
        }


# --------------------------------------------------------------------------- #
# Training entry
# --------------------------------------------------------------------------- #
def train_deep(df: pd.DataFrame,
               feature_columns: list[str] | None = None,
               version: str = DEFAULT_VERSION,
               random_state: int = 1337,
               cnn_epochs: int | None = None,
               ae_epochs: int | None = None,
               batch_size: int = 512,
               val_size: float = 0.2,
               oversample: bool = False,
               max_rows: int | None = 300_000,
               cnn_config: CNNLSTMConfig | None = None,
               ae_config: AutoencoderConfig | None = None) -> DeepTrainingResult:
    """Train both deep models and persist their artifacts.

    Args:
        df: Cleaned training frame with ``label`` and ``family`` columns.
        feature_columns: Numeric features. Defaults to every numeric column
            excluding the targets.
        version: Semver of the artifact directories.
        random_state: Global seed.
        cnn_epochs: Override for CNN-LSTM epochs.
        ae_epochs: Override for autoencoder epochs.
        batch_size: Batch size for both models.
        val_size: Validation fraction.
        oversample: Oversample minority classes in the CNN-LSTM training
            split.
        max_rows: Optional cap on training rows.
        cnn_config: Optional CNN-LSTM architecture override.
        ae_config: Optional autoencoder architecture override.

    Returns:
        A populated :class:`DeepTrainingResult`.

    Raises:
        ModelError: If training fails.
    """
    set_global_seed(random_state)
    if df.empty:
        raise ModelError("cannot train deep models on an empty frame")
    for required in ("label", "family"):
        if required not in df.columns:
            raise ModelError(f"training frame missing column {required!r}")

    # Deterministic subsample.
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)].reset_index(drop=True)

    if feature_columns is None:
        feature_columns = [
            c for c in working.columns
            if c not in {"label", "family"} and np.issubdtype(working[c].dtype, np.number)
        ]
    if not feature_columns:
        raise ModelError("no numeric feature columns available for the deep models")

    mixed_precision = enable_mixed_precision_if_gpu()

    with Timer("deep.train.cnn_lstm") as t_cnn:
        cnn_result = _train_cnn(
            working,
            feature_columns=feature_columns,
            version=version,
            random_state=random_state,
            epochs=cnn_epochs,
            batch_size=batch_size,
            val_size=val_size,
            oversample=oversample,
            cnn_config=cnn_config,
            mixed_precision=mixed_precision,
        )
        cnn_result.elapsed_seconds = float(t_cnn.elapsed or 0.0)

    with Timer("deep.train.autoencoder") as t_ae:
        ae_result = _train_autoencoder(
            working,
            feature_columns=feature_columns,
            version=version,
            random_state=random_state,
            epochs=ae_epochs,
            batch_size=batch_size,
            ae_config=ae_config,
        )
        ae_result.elapsed_seconds = float(t_ae.elapsed or 0.0)

    report_path = PATHS.artifacts_reports / f"deep_training_{version}.json"
    report = DeepTrainingResult(
        cnn_lstm=cnn_result,
        autoencoder=ae_result,
        report_path=rel(report_path),
    )
    write_json(report.as_dict(), report_path, indent=2)

    _LOG.info(
        "deep training complete",
        extra={
            "cnn_macro_f1": cnn_result.best_val_macro_f1,
            "ae_threshold": ae_result.error_distribution.get("threshold", 0.0),
            "report_path": rel(report_path),
        },
    )
    return report


# --------------------------------------------------------------------------- #
# CNN-LSTM pipeline
# --------------------------------------------------------------------------- #
def _train_cnn(df: pd.DataFrame,
               feature_columns: list[str],
               version: str,
               random_state: int,
               epochs: int | None,
               batch_size: int,
               val_size: float,
               oversample: bool,
               cnn_config: CNNLSTMConfig | None,
               mixed_precision: bool) -> CNNLSTMTrainingResult:
    """Train the CNN-LSTM classifier and persist its artifacts.

    Args:
        df: Cleaned training frame.
        feature_columns: Numeric features.
        version: Semver.
        random_state: Seed.
        epochs: Optional epoch override.
        batch_size: Batch size.
        val_size: Validation fraction.
        oversample: Oversample minority classes.
        cnn_config: Optional architecture override.
        mixed_precision: Whether mixed precision was enabled.

    Returns:
        A populated :class:`CNNLSTMTrainingResult`.

    Raises:
        ModelError: If training fails.
    """
    splits = build_classification_datasets(
        df,
        feature_columns=feature_columns,
        label_column="label",
        val_size=val_size,
        batch_size=batch_size,
        seed=random_state,
        oversample=oversample,
    )
    config = cnn_config or CNNLSTMConfig(
        window=min(splits.n_features, 32),
        n_features=splits.n_features,
        n_classes=splits.n_classes,
    )
    # Align the config to the dataset just built.
    config.n_features = splits.n_features
    config.n_classes = splits.n_classes
    config.window = min(config.window, max(1, splits.n_features))

    model = CNNLSTM(config=config).build().compile(class_weights=splits.class_weights)
    model.classes_ = list(splits.classes)
    checkpoint_path = CNN_LSTM_DIR / version / "best_weights.h5"
    callbacks, macro_cb = build_default_callbacks(
        val_dataset=splits.val,
        n_classes=splits.n_classes,
        checkpoint_path=checkpoint_path,
        patience=5,
    )
    history = model.fit(
        splits.train,
        splits.val,
        epochs=epochs,
        callbacks=callbacks,
        verbose=2,
    )
    model.save(CNN_LSTM_DIR / version)

    epochs_trained = len(history.get("loss", []))
    best_macro = max(
        (entry["val_macro_f1"] for entry in macro_cb.history),
        default=0.0,
    )
    return CNNLSTMTrainingResult(
        version=version,
        model_dir=rel(CNN_LSTM_DIR / version),
        n_train=splits.n_train,
        n_val=splits.n_val,
        n_classes=splits.n_classes,
        classes=list(splits.classes),
        n_features=splits.n_features,
        history=history,
        best_val_macro_f1=float(best_macro),
        epochs_trained=int(epochs_trained),
        class_weights=dict(splits.class_weights),
        class_distribution=dict(splits.class_distribution),
        mixed_precision=bool(mixed_precision),
        random_state=int(random_state),
    )


# --------------------------------------------------------------------------- #
# Autoencoder pipeline
# --------------------------------------------------------------------------- #
def _train_autoencoder(df: pd.DataFrame,
                       feature_columns: list[str],
                       version: str,
                       random_state: int,
                       epochs: int | None,
                       batch_size: int,
                       ae_config: AutoencoderConfig | None) -> AutoencoderTrainingResult:
    """Train the benign autoencoder and persist its artifacts.

    Args:
        df: Cleaned training frame.
        feature_columns: Numeric features.
        version: Semver.
        random_state: Seed.
        epochs: Optional epoch override.
        batch_size: Batch size.
        ae_config: Optional architecture override.

    Returns:
        A populated :class:`AutoencoderTrainingResult`.

    Raises:
        ModelError: If training fails.
    """
    benign = build_benign_dataset(
        df,
        feature_columns=feature_columns,
        family_column="family",
        batch_size=batch_size,
        seed=random_state,
    )
    config = ae_config or AutoencoderConfig(
        input_dim=benign.n_features,
        batch_size=batch_size,
    )
    config.input_dim = benign.n_features
    config.batch_size = batch_size

    model = Autoencoder(config=config).build().compile()
    reconstruction_dataset = benign.dataset.map(lambda features: (features, features))
    history = model.fit(reconstruction_dataset, epochs=epochs, verbose=2)

    # Fit anomaly threshold on the benign errors.
    benign_X = df.loc[df["family"].astype(str).str.lower().eq("benign"),
                      feature_columns].astype("float32").fillna(0.0).to_numpy()
    distribution = model.fit_threshold(benign_X)
    model.save(AUTOENCODER_DIR / version)

    return AutoencoderTrainingResult(
        version=version,
        model_dir=rel(AUTOENCODER_DIR / version),
        n_benign=benign.n_rows,
        n_features=benign.n_features,
        history=history,
        error_distribution=distribution.as_dict(),
        epochs_trained=len(history.get("loss", [])),
        random_state=int(random_state),
    )


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
@dataclass
class LoadedDeepModels:
    """Bundle of loaded deep models.

    Attributes:
        cnn_lstm: Loaded :class:`CNNLSTM`.
        autoencoder: Loaded :class:`Autoencoder`.
        cnn_dir: Repo-relative directory of the CNN-LSTM.
        ae_dir: Repo-relative directory of the autoencoder.
    """

    cnn_lstm: CNNLSTM
    autoencoder: Autoencoder
    cnn_dir: str
    ae_dir: str


def load_deep_models(version: str = DEFAULT_VERSION) -> LoadedDeepModels:
    """Load both deep models.

    Args:
        version: Semver of the artifact directories.

    Returns:
        A :class:`LoadedDeepModels`.

    Raises:
        ModelError: If either artifact directory is missing or loading
            fails.
    """
    cnn_dir = CNN_LSTM_DIR / version
    ae_dir = AUTOENCODER_DIR / version
    if not cnn_dir.exists():
        raise ModelError(f"CNN-LSTM artifact not found: {rel(cnn_dir)}")
    if not ae_dir.exists():
        raise ModelError(f"autoencoder artifact not found: {rel(ae_dir)}")
    cnn = CNNLSTM.load(cnn_dir)
    ae = Autoencoder.load(ae_dir)
    _LOG.info("deep models loaded", extra={"version": version})
    return LoadedDeepModels(
        cnn_lstm=cnn,
        autoencoder=ae,
        cnn_dir=rel(cnn_dir),
        ae_dir=rel(ae_dir),
    )