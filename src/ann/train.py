# FILE: src/ann/train.py
"""Training pipeline for the ANN models.

Trains a specified ANN backend (sklearn or Keras), runs stratified
cross-validation, persists the best estimator, and writes a learning
curve report. The function is backend-agnostic — it accepts a single
:class:`~src.ann.mlp.ANNModel` and handles both.

Pipeline:

1. Optional deterministic subsample.
2. ``StratifiedKFold`` cross-validation (config: ``cv_folds``).
3. For each fold, clone the builder and fit on the fold's training split,
   score the fold's validation split (macro-F1).
4. Refit a final model on the whole frame and persist it under
   ``artifacts/models/ann/<backend>/<version>/``.
5. Return a :class:`ANNTrainResult` with fold-level metrics, learning
   curves (sklearn's ``loss_curve_`` or Keras's ``history``), and the
   final model's state summary.

Synopsis objective served: §4.7 ANN training; dashboard page 07.

Side effects: writes ``artifacts/models/ann/...`` and
``artifacts/reports/ann_training_<backend>_<version>.json``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from config.paths import PATHS, rel
from src.ann.mlp import (
    ANNModel,
    KerasMLP,
    KerasMLPConfig,
    SklearnMLP,
    SklearnMLPConfig,
    build_ann,
)
from src.utils.io import write_json
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer
from src.utils.validate import ModelError

_LOG = get_logger("ann.train")

MODEL_ROOT: Path = PATHS.artifacts_models / "ann"
DEFAULT_VERSION: str = "0.1.0"


# --------------------------------------------------------------------------- #
# Result dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class FoldResult:
    """Result of one cross-validation fold.

    Attributes:
        fold: Zero-indexed fold number.
        n_train: Training rows in this fold.
        n_val: Validation rows in this fold.
        macro_f1: Macro-F1 on the validation split.
        accuracy: Top-1 accuracy on the validation split.
    """

    fold: int
    n_train: int
    n_val: int
    macro_f1: float
    accuracy: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the fold metrics.
        """
        return asdict(self)


@dataclass
class ANNTrainResult:
    """Summary of an ANN training run.

    Attributes:
        backend: ``"sklearn"`` or ``"keras"``.
        version: Semver of the artifact.
        model_dir: Repo-relative artifact directory.
        n_rows: Number of training rows after any subsample.
        n_features: Feature dimension.
        n_classes: Number of classes.
        classes: Ordered class labels.
        folds: Per-fold results.
        mean_macro_f1: Mean CV macro-F1.
        std_macro_f1: Std of CV macro-F1.
        final_macro_f1: Validation macro-F1 of the refit-on-all model (on
            the held-out portion of a final 80/20 split).
        learning_curves: Learning-curve data (backend-dependent).
        config: Serialised backend config.
        elapsed_seconds: Wall-clock cost.
        trained_at: ISO-8601 timestamp.
        random_state: Seed used.
    """

    backend: str
    version: str
    model_dir: str
    n_rows: int
    n_features: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    folds: list[FoldResult] = field(default_factory=list)
    mean_macro_f1: float = 0.0
    std_macro_f1: float = 0.0
    final_macro_f1: float = 0.0
    learning_curves: dict[str, list[float]] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    trained_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    random_state: int = 1337

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields.
        """
        return {
            "backend": self.backend,
            "version": self.version,
            "model_dir": self.model_dir,
            "n_rows": int(self.n_rows),
            "n_features": int(self.n_features),
            "n_classes": int(self.n_classes),
            "classes": list(self.classes),
            "folds": [f.as_dict() for f in self.folds],
            "mean_macro_f1": float(self.mean_macro_f1),
            "std_macro_f1": float(self.std_macro_f1),
            "final_macro_f1": float(self.final_macro_f1),
            "learning_curves": {k: list(v) for k, v in self.learning_curves.items()},
            "config": self.config,
            "elapsed_seconds": float(self.elapsed_seconds),
            "trained_at": self.trained_at,
            "random_state": int(self.random_state),
        }


# --------------------------------------------------------------------------- #
# Training entry
# --------------------------------------------------------------------------- #
def train_ann(df: pd.DataFrame,
              backend: str = "sklearn",
              feature_columns: list[str] | None = None,
              label_column: str = "label",
              version: str = DEFAULT_VERSION,
              cv_folds: int = 5,
              random_state: int = 1337,
              max_rows: int | None = 200_000,
              sklearn_config: SklearnMLPConfig | None = None,
              keras_config: KerasMLPConfig | None = None) -> ANNTrainResult:
    """Train and evaluate an ANN.

    Args:
        df: Cleaned training frame with ``label_column``.
        backend: ``"sklearn"`` or ``"keras"``.
        feature_columns: Numeric features. Defaults to every numeric column
            except the label.
        label_column: Target column.
        version: Semver of the artifact directory.
        cv_folds: Stratified cross-validation folds.
        random_state: Global seed.
        max_rows: Optional deterministic subsample cap.
        sklearn_config: Optional sklearn MLP config override.
        keras_config: Optional Keras MLP config override.

    Returns:
        A populated :class:`ANNTrainResult`.

    Raises:
        ModelError: If the frame is malformed or training fails.
    """
    if df.empty:
        raise ModelError("cannot train ANN on an empty frame")
    if label_column not in df.columns:
        raise ModelError(f"label column {label_column!r} missing")
    if feature_columns is None:
        feature_columns = [
            c for c in df.columns
            if c != label_column and np.issubdtype(df[c].dtype, np.number)
        ]
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no numeric feature present in DataFrame")

    set_global_seed(random_state)
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)].reset_index(drop=True)

    X = working[present].astype("float32").fillna(0.0).to_numpy()
    y = working[label_column].astype(str).to_numpy()

    builder: Callable[[], ANNModel] = _make_builder(backend, sklearn_config, keras_config)

    with Timer(f"ann.train.{backend}") as t:
        folds = _run_cross_validation(builder, X, y, cv_folds, random_state)
        mean_f1 = float(np.mean([f.macro_f1 for f in folds])) if folds else 0.0
        std_f1 = float(np.std([f.macro_f1 for f in folds])) if folds else 0.0

        final = builder().fit(X, y)
        final_macro, final_curves = _evaluate_final(final, X, y, random_state)

        model_dir = MODEL_ROOT / backend / version
        model_dir.mkdir(parents=True, exist_ok=True)
        _persist(final, model_dir, backend)

    result = ANNTrainResult(
        backend=backend,
        version=version,
        model_dir=rel(model_dir),
        n_rows=int(X.shape[0]),
        n_features=int(X.shape[1]),
        n_classes=int(len(final.classes)),
        classes=list(final.classes),
        folds=folds,
        mean_macro_f1=mean_f1,
        std_macro_f1=std_f1,
        final_macro_f1=final_macro,
        learning_curves=final_curves,
        config=_config_dict(backend, final),
        elapsed_seconds=float(t.elapsed or 0.0),
        random_state=int(random_state),
    )

    report_path = PATHS.artifacts_reports / f"ann_training_{backend}_{version}.json"
    write_json(result.as_dict(), report_path, indent=2)

    _LOG.info(
        "ANN training complete",
        extra={
            "backend": backend,
            "mean_macro_f1": mean_f1,
            "final_macro_f1": final_macro,
            "elapsed_seconds": result.elapsed_seconds,
        },
    )
    return result


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_builder(backend: str,
                  sklearn_config: SklearnMLPConfig | None,
                  keras_config: KerasMLPConfig | None) -> Callable[[], ANNModel]:
    """Return a factory for fresh ANN instances.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        sklearn_config: Optional sklearn config.
        keras_config: Optional Keras config.

    Returns:
        A zero-argument callable producing a fresh :class:`ANNModel`.
    """
    if backend == "sklearn":
        cfg = sklearn_config or SklearnMLPConfig.from_config()
        return lambda: SklearnMLP(config=cfg)
    if backend == "keras":
        cfg = keras_config or KerasMLPConfig.from_config()
        return lambda: KerasMLP(config=cfg)
    raise ModelError(f"unknown ANN backend {backend!r}")


def _run_cross_validation(builder: Callable[[], ANNModel],
                          X: np.ndarray,
                          y: np.ndarray,
                          cv_folds: int,
                          random_state: int) -> list[FoldResult]:
    """Run stratified k-fold CV.

    Args:
        builder: Factory for fresh models.
        X: Feature matrix.
        y: Label vector.
        cv_folds: Number of folds.
        random_state: Seed for the split.

    Returns:
        List of :class:`FoldResult`.

    Raises:
        ModelError: If a fold fails or fewer than 2 classes are present.
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ModelError("need at least 2 classes for cross-validation")
    effective_folds = int(max(2, min(int(cv_folds), int(counts.min()))))

    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    results: list[FoldResult] = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        model = builder()
        try:
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_val)
            predictions = np.argmax(proba, axis=1)
            labels = np.array(model.classes, dtype=object)
            y_val_pred = labels[predictions]
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"fold {fold_idx} failed: {exc}") from exc
        macro_f1 = float(f1_score(y_val, y_val_pred, average="macro", zero_division=0))
        accuracy = float(np.mean(y_val == y_val_pred))
        results.append(
            FoldResult(
                fold=fold_idx,
                n_train=int(len(train_idx)),
                n_val=int(len(val_idx)),
                macro_f1=macro_f1,
                accuracy=accuracy,
            )
        )
    return results


def _evaluate_final(model: ANNModel,
                    X: np.ndarray,
                    y: np.ndarray,
                    random_state: int) -> tuple[float, dict[str, list[float]]]:
    """Evaluate the refit model on a final held-out split + extract curves.

    Args:
        model: Fitted model.
        X: Full feature matrix.
        y: Full label vector.
        random_state: Seed for the split.

    Returns:
        Tuple ``(macro_f1, learning_curves)``.
    """
    from sklearn.model_selection import train_test_split

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=random_state,
        )
        eval_model = _clone_model(model)
        eval_model.fit(X_tr, y_tr)
        proba = eval_model.predict_proba(X_te)
        predictions = np.argmax(proba, axis=1)
        labels = np.array(eval_model.classes, dtype=object)
        y_pred = labels[predictions]
        final_f1 = float(f1_score(y_te, y_pred, average="macro", zero_division=0))
        curves = eval_model.history.as_dict()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("final evaluation failed", extra={"error": str(exc)})
        final_f1 = 0.0
        curves = model.history.as_dict()
    return final_f1, curves


def _clone_model(model: ANNModel) -> ANNModel:
    """Return a fresh instance of the same backend/config as ``model``.

    Args:
        model: Source model (used only for its config).

    Returns:
        A new unfitted instance.
    """
    if isinstance(model, SklearnMLP):
        return SklearnMLP(config=model.config)
    if isinstance(model, KerasMLP):
        return KerasMLP(config=model.config)
    raise ModelError(f"cannot clone unknown model type {type(model).__name__}")


def _config_dict(backend: str, model: ANNModel) -> dict[str, Any]:
    """Return the serialised config of ``model``.

    Args:
        backend: Backend identifier.
        model: Fitted model.

    Returns:
        Config dict.
    """
    if isinstance(model, SklearnMLP):
        return {"backend": backend, **asdict(model.config)}
    if isinstance(model, KerasMLP):
        return {"backend": backend, **asdict(model.config)}
    return {"backend": backend}


def _persist(model: ANNModel, model_dir: Path, backend: str) -> None:
    """Persist the fitted model using the backend's save method.

    Args:
        model: Fitted model.
        model_dir: Destination directory.
        backend: Backend identifier.

    Raises:
        ModelError: If the save fails.
    """
    try:
        if backend == "sklearn":
            model.save(model_dir / "model.joblib")
        elif backend == "keras":
            model.save(model_dir)
        else:
            raise ModelError(f"unknown backend {backend!r}")
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed persisting ANN: {exc}") from exc


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
@dataclass
class LoadedANN:
    """Bundle of a loaded ANN model + its backend identifier.

    Attributes:
        model: Fitted :class:`ANNModel`.
        backend: Backend identifier.
        model_dir: Repo-relative directory.
    """

    model: ANNModel
    backend: str
    model_dir: str


def load_ann(backend: str, version: str = DEFAULT_VERSION) -> LoadedANN:
    """Load a persisted ANN.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        version: Semver of the artifact.

    Returns:
        A :class:`LoadedANN`.

    Raises:
        ModelError: If the artifact is missing or malformed.
    """
    model_dir = MODEL_ROOT / backend / version
    if not model_dir.exists():
        raise ModelError(f"ANN artifact not found: {rel(model_dir)}")
    if backend == "sklearn":
        model = SklearnMLP.load(model_dir / "model.joblib")
    elif backend == "keras":
        model = KerasMLP.load(model_dir)
    else:
        raise ModelError(f"unknown backend {backend!r}")
    return LoadedANN(model=model, backend=backend, model_dir=rel(model_dir))