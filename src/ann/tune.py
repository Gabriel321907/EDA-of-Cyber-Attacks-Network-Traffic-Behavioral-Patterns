# FILE: src/ann/tune.py
"""Hyperparameter tuning for the ANN models.

Two tuners are provided:

* :func:`tune_sklearn_mlp` — a grid search over
  ``(hidden_layer_sizes, alpha, learning_rate_init)`` using the
  ``StratifiedKFold`` macro-F1 objective.
* :func:`tune_keras_mlp` — a smaller grid over
  ``(hidden, dropout, learning_rate)`` evaluated with the same objective.

Both tuners subsample the frame (deterministically) for speed, write a
JSON report, and return a sorted list of :class:`TuningResult`.

The grid itself is configured in ``config/models.yaml:ann_tuning_grid`` and
can be overridden via keyword arguments. Any grid point whose fold crashes
is logged and skipped — a single bad point must not kill the run.

Synopsis objective served: §4.7 ANN tuning; dashboard page 07.

Side effects: writes ``artifacts/reports/ann_tuning_<backend>.json``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any, Callable, Iterable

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
)
from src.utils.io import load_models_config, write_json
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer
from src.utils.validate import ModelError

_LOG = get_logger("ann.tune")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class TuningResult:
    """Outcome of one hyperparameter configuration.

    Attributes:
        backend: ``"sklearn"`` or ``"keras"``.
        params: The configuration dict used.
        mean_macro_f1: Mean CV macro-F1.
        std_macro_f1: Std CV macro-F1.
        fold_scores: List of per-fold macro-F1.
        error: Optional error message if the point failed.
    """

    backend: str
    params: dict[str, Any]
    mean_macro_f1: float = 0.0
    std_macro_f1: float = 0.0
    fold_scores: list[float] = field(default_factory=list)
    error: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the tuning result.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Public entry points
# --------------------------------------------------------------------------- #
def tune_sklearn_mlp(df: pd.DataFrame,
                     feature_columns: list[str] | None = None,
                     label_column: str = "label",
                     cv_folds: int = 5,
                     max_rows: int | None = 50_000,
                     random_state: int = 1337,
                     grid: dict[str, Iterable[Any]] | None = None) -> list[TuningResult]:
    """Grid-tune the sklearn MLP.

    Args:
        df: Training frame.
        feature_columns: Numeric features. Defaults to every numeric
            non-label column.
        label_column: Target column.
        cv_folds: Fold count for CV.
        max_rows: Deterministic subsample cap.
        random_state: Global seed.
        grid: Optional grid override. Defaults to the config file.

    Returns:
        List of :class:`TuningResult` sorted by mean macro-F1 descending.

    Raises:
        ModelError: If the frame is malformed.
    """
    grid = grid or _load_default_sklearn_grid()
    return _tune("sklearn", df, feature_columns, label_column, cv_folds,
                 max_rows, random_state, grid)


def tune_keras_mlp(df: pd.DataFrame,
                   feature_columns: list[str] | None = None,
                   label_column: str = "label",
                   cv_folds: int = 3,
                   max_rows: int | None = 30_000,
                   random_state: int = 1337,
                   grid: dict[str, Iterable[Any]] | None = None) -> list[TuningResult]:
    """Grid-tune the Keras MLP.

    Args:
        df: Training frame.
        feature_columns: Numeric features.
        label_column: Target column.
        cv_folds: Fold count for CV.
        max_rows: Deterministic subsample cap.
        random_state: Global seed.
        grid: Optional grid override. Defaults to a small built-in grid.

    Returns:
        List of :class:`TuningResult` sorted by mean macro-F1 descending.

    Raises:
        ModelError: If the frame is malformed.
    """
    grid = grid or _load_default_keras_grid()
    return _tune("keras", df, feature_columns, label_column, cv_folds,
                 max_rows, random_state, grid)


# --------------------------------------------------------------------------- #
# Core tuner
# --------------------------------------------------------------------------- #
def _tune(backend: str,
          df: pd.DataFrame,
          feature_columns: list[str] | None,
          label_column: str,
          cv_folds: int,
          max_rows: int | None,
          random_state: int,
          grid: dict[str, Iterable[Any]]) -> list[TuningResult]:
    """Shared tuning implementation.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        df: Training frame.
        feature_columns: Numeric features.
        label_column: Target column.
        cv_folds: Fold count.
        max_rows: Subsample cap.
        random_state: Seed.
        grid: Grid spec.

    Returns:
        List of :class:`TuningResult` sorted by mean macro-F1 descending.

    Raises:
        ModelError: If the frame is malformed.
    """
    if df.empty:
        raise ModelError("cannot tune on an empty frame")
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
    grid_keys = list(grid.keys())
    grid_values = [list(v) for v in grid.values()]

    results: list[TuningResult] = []
    with Timer(f"ann.tune.{backend}") as t:
        for combo in product(*grid_values):
            params = dict(zip(grid_keys, combo))
            try:
                fold_scores = _evaluate_point(backend, X, y, params, cv_folds, random_state)
            except Exception as exc:  # noqa: BLE001
                _LOG.warning(
                    "tuning point failed",
                    extra={"backend": backend, "params": params, "error": str(exc)},
                )
                results.append(TuningResult(
                    backend=backend,
                    params=dict(params),
                    error=str(exc),
                ))
                continue
            results.append(TuningResult(
                backend=backend,
                params=dict(params),
                mean_macro_f1=float(np.mean(fold_scores)) if fold_scores else 0.0,
                std_macro_f1=float(np.std(fold_scores)) if fold_scores else 0.0,
                fold_scores=fold_scores,
            ))
    results.sort(key=lambda r: -r.mean_macro_f1)

    report_path = PATHS.artifacts_reports / f"ann_tuning_{backend}.json"
    write_json(
        {
            "generated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "backend": backend,
            "n_points": len(results),
            "elapsed_seconds": float(t.elapsed or 0.0),
            "results": [r.as_dict() for r in results],
        },
        report_path,
        indent=2,
    )
    _LOG.info(
        "tuning complete",
        extra={
            "backend": backend,
            "n_points": len(results),
            "best_macro_f1": results[0].mean_macro_f1 if results else 0.0,
        },
    )
    return results


def _evaluate_point(backend: str,
                    X: np.ndarray,
                    y: np.ndarray,
                    params: dict[str, Any],
                    cv_folds: int,
                    random_state: int) -> list[float]:
    """Evaluate one hyperparameter combination via CV.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        X: Feature matrix.
        y: Label vector.
        params: Configuration dict.
        cv_folds: Fold count.
        random_state: Seed.

    Returns:
        List of per-fold macro-F1 values.

    Raises:
        ModelError: If any fold fails.
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    if len(unique_classes) < 2:
        raise ModelError("need at least 2 classes")
    effective_folds = int(max(2, min(int(cv_folds), int(counts.min()))))
    skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
    builder: Callable[[], ANNModel] = _make_builder(backend, params, random_state)
    scores: list[float] = []
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        model = builder()
        try:
            model.fit(X[train_idx], y[train_idx])
            proba = model.predict_proba(X[val_idx])
            predictions = np.argmax(proba, axis=1)
            labels = np.array(model.classes, dtype=object)
            y_pred = labels[predictions]
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"fold {fold_idx} failed: {exc}") from exc
        scores.append(float(f1_score(y[val_idx], y_pred, average="macro", zero_division=0)))
    return scores


def _make_builder(backend: str,
                  params: dict[str, Any],
                  random_state: int) -> Callable[[], ANNModel]:
    """Return a factory for models built from ``params``.

    Args:
        backend: ``"sklearn"`` or ``"keras"``.
        params: Hyperparameter dict.
        random_state: Seed.

    Returns:
        A zero-argument callable producing a fresh :class:`ANNModel`.

    Raises:
        ModelError: If ``backend`` is unknown.
    """
    if backend == "sklearn":
        cfg = SklearnMLPConfig(
            hidden_layer_sizes=tuple(params.get("hidden_layer_sizes", (128, 64))),
            alpha=float(params.get("alpha", 1.0e-4)),
            learning_rate_init=float(params.get("learning_rate_init", 1.0e-3)),
            random_state=random_state,
        )
        return lambda: SklearnMLP(config=cfg)
    if backend == "keras":
        cfg = KerasMLPConfig(
            hidden=tuple(params.get("hidden", (256, 128, 64))),
            dropout=float(params.get("dropout", 0.3)),
            learning_rate=float(params.get("learning_rate", 1.0e-3)),
            random_state=random_state,
        )
        return lambda: KerasMLP(config=cfg)
    raise ModelError(f"unknown ANN backend {backend!r}")


# --------------------------------------------------------------------------- #
# Default grids
# --------------------------------------------------------------------------- #
def _load_default_sklearn_grid() -> dict[str, Iterable[Any]]:
    """Return the sklearn grid from ``config/models.yaml``.

    Returns:
        Grid dict with keys ``hidden_layer_sizes``, ``alpha``,
        ``learning_rate_init``.
    """
    try:
        raw = load_models_config()
    except Exception:  # noqa: BLE001
        raw = {}
    block = (raw.get("ann_tuning_grid", {}) or {})
    hidden = block.get("hidden_layer_sizes", [[128, 64], [256, 128], [256, 128, 64]])
    hidden_tuples = [tuple(h) for h in hidden]
    alphas = block.get("alpha", [1.0e-5, 1.0e-4, 1.0e-3])
    lrs = block.get("learning_rate_init", [1.0e-3, 5.0e-4])
    return {
        "hidden_layer_sizes": hidden_tuples,
        "alpha": alphas,
        "learning_rate_init": lrs,
    }


def _load_default_keras_grid() -> dict[str, Iterable[Any]]:
    """Return a small default Keras grid.

    Returns:
        Grid dict with keys ``hidden``, ``dropout``, ``learning_rate``.
    """
    return {
        "hidden": [(128, 64), (256, 128, 64)],
        "dropout": [0.2, 0.3],
        "learning_rate": [1.0e-3, 5.0e-4],
    }


# --------------------------------------------------------------------------- #
# Convenience: persist best configuration
# --------------------------------------------------------------------------- #
def persist_best_config(results: list[TuningResult],
                        output_path: Path | None = None) -> Path:
    """Write the best configuration to a JSON file for downstream training.

    Args:
        results: Sorted tuning results.
        output_path: Optional destination. Defaults to
            ``artifacts/reports/ann_best_config.json``.

    Returns:
        The destination path.

    Raises:
        ModelError: If ``results`` is empty or contains no successful point.

    Side effects:
        Writes the JSON file.
    """
    if not results:
        raise ModelError("no tuning results to persist")
    successful = [r for r in results if not r.error]
    if not successful:
        raise ModelError("no successful tuning point to persist")
    best = successful[0]
    path = output_path or (PATHS.artifacts_reports / "ann_best_config.json")
    write_json(
        {
            "backend": best.backend,
            "params": dict(best.params),
            "mean_macro_f1": float(best.mean_macro_f1),
            "std_macro_f1": float(best.std_macro_f1),
        },
        path,
        indent=2,
    )
    _LOG.info("best config persisted", extra={"path": rel(path)})
    return path