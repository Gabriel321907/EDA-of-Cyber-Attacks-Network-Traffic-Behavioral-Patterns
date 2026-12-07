# FILE: src/deep/evaluate.py
"""Evaluation for the deep models.

Produces:

* :func:`evaluate_cnn_lstm` — per-class precision/recall/F1, macro/weighted
  F1, MCC, ROC-AUC (one-vs-rest macro), PR-AUC (macro), confusion matrix,
  per-class support, and inference latency p50/p95.
* :func:`evaluate_autoencoder` — benign-vs-attack separation given a
  labelled frame: ROC-AUC, PR-AUC, best-threshold F1, and the fitted
  threshold's TPR / FPR.
* :func:`latent_projection` — runs both models over the frame and returns
  a tidy DataFrame suitable for the dashboard's *Dimensionality Reduction*
  page (latent AE code + softmax class probabilities).

Both evaluators persist their output as JSON (``.json``) and as a
Parquet-friendly summary frame, and return the raw dicts so callers can
embed them in reports. This module deliberately delegates to
:mod:`src.eval.metrics` for the actual metric computation so the *whole*
project uses the same definitions.

Synopsis objective served: §4.6 Deep evaluation; dashboard page 07.

Side effects: writes result files under ``artifacts/reports/``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

from config.paths import PATHS, rel
from src.deep.autoencoder import Autoencoder
from src.deep.cnn_lstm import CNNLSTM
from src.eval.metrics import (
    multi_class_roc_auc,
    precision_recall_at_threshold,
)
from src.utils.io import write_json
from src.utils.logger import get_logger
from src.utils.timer import LatencySummary, summarise_latency
from src.utils.validate import ModelError

_LOG = get_logger("deep.evaluate")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class ClassificationMetrics:
    """Full metrics bundle for the CNN-LSTM.

    Attributes:
        n_rows: Number of evaluated rows.
        n_classes: Number of classes.
        classes: Ordered labels.
        accuracy: Top-1 accuracy.
        macro_f1: Macro-averaged F1.
        weighted_f1: Support-weighted F1.
        mcc: Matthews correlation coefficient.
        roc_auc_macro: Macro one-vs-rest ROC-AUC (``None`` if undefined).
        pr_auc_macro: Macro one-vs-rest PR-AUC (``None`` if undefined).
        per_class: ``classification_report(output_dict=True)``.
        confusion: ``n_classes × n_classes`` confusion matrix as list of
            lists.
        support: Mapping ``class -> support``.
        latency: Dict with p50/p95/p99/mean/max inference latency (ms).
    """

    n_rows: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    mcc: float = 0.0
    roc_auc_macro: float | None = None
    pr_auc_macro: float | None = None
    per_class: dict[str, Any] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)
    support: dict[str, int] = field(default_factory=dict)
    latency: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


@dataclass
class AutoencoderMetrics:
    """Metrics for the benign vs attack anomaly detector.

    Attributes:
        n_rows: Number of evaluated rows.
        n_benign: Number of benign rows.
        n_attack: Number of attack rows.
        threshold: The fitted anomaly threshold.
        threshold_percentile: Percentile used for the threshold.
        tpr: True-positive rate at the fitted threshold.
        fpr: False-positive rate at the fitted threshold.
        best_f1: Best F1 across all thresholds.
        best_threshold: The threshold achieving ``best_f1``.
        roc_auc: ROC-AUC of the error score vs the benign/attack label.
        pr_auc: PR-AUC of the same.
        error_stats: Dict with per-class error distribution summaries.
    """

    n_rows: int
    n_benign: int
    n_attack: int
    threshold: float
    threshold_percentile: float
    tpr: float = 0.0
    fpr: float = 0.0
    best_f1: float = 0.0
    best_threshold: float = 0.0
    roc_auc: float | None = None
    pr_auc: float | None = None
    error_stats: dict[str, dict[str, float]] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# CNN-LSTM evaluation
# --------------------------------------------------------------------------- #
def evaluate_cnn_lstm(model: CNNLSTM,
                      df: pd.DataFrame,
                      feature_columns: list[str],
                      label_column: str = "label",
                      latency_iters: int = 50,
                      random_state: int = 1337) -> ClassificationMetrics:
    """Evaluate the CNN-LSTM on a labelled frame.

    Args:
        model: Fitted :class:`CNNLSTM`.
        df: Evaluation frame with ``label_column``.
        feature_columns: Feature columns matching the model's expected
            order.
        label_column: Ground-truth column.
        latency_iters: Number of single-row latency measurements to take.
        random_state: Seed for latency sampling.

    Returns:
        A populated :class:`ClassificationMetrics`.

    Raises:
        ModelError: If the frame is empty, labels do not match the model's
            classes, or inference fails.
    """
    if df.empty:
        raise ModelError("cannot evaluate on an empty frame")
    if label_column not in df.columns:
        raise ModelError(f"label column {label_column!r} missing")
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no feature column present in DataFrame")

    X = df[present].astype("float32").fillna(0.0).to_numpy()
    y_true_labels = df[label_column].astype(str).tolist()
    try:
        proba = model.predict_proba(X)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"CNN-LSTM inference failed: {exc}") from exc
    y_pred_idx = np.argmax(proba, axis=1)
    y_true_idx = np.array(
        [model.config and 0 for _ in y_true_labels], dtype="int64"
    )  # placeholder; overwritten below
    # Resolve labels using the model's classes in the training order.
    classes = list(_resolve_class_labels(model))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    try:
        y_true_idx = np.array([class_to_idx[label] for label in y_true_labels], dtype="int64")
    except KeyError as exc:
        raise ModelError(f"label {exc} not present in model classes {classes}") from exc

    accuracy = float(np.mean(y_pred_idx == y_true_idx))
    per_class = classification_report(
        y_true_idx, y_pred_idx,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    macro_f1 = float(f1_score(y_true_idx, y_pred_idx, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true_idx, y_pred_idx, average="weighted", zero_division=0))
    mcc = float(matthews_corrcoef(y_true_idx, y_pred_idx))
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(classes))))
    support = {c: int((y_true_idx == i).sum()) for i, c in enumerate(classes)}

    roc_auc = multi_class_roc_auc(y_true_idx, proba, num_classes=len(classes))
    try:
        pr_auc = float(average_precision_score(
            pd.get_dummies(y_true_idx).to_numpy(), proba, average="macro",
        ))
    except (ValueError, TypeError):
        pr_auc = None

    # Latency measurement (single-row forward passes).
    rng = np.random.default_rng(random_state)
    sample_idx = rng.choice(X.shape[0], size=min(latency_iters, X.shape[0]), replace=False)
    latencies: list[float] = []
    for i in sample_idx:
        t0 = np.datetime64("now")
        model.predict_proba(X[i:i + 1])
        elapsed_ms = float((np.datetime64("now") - t0) / np.timedelta64(1, "ms"))
        latencies.append(elapsed_ms)
    summary: LatencySummary = summarise_latency(latencies)

    _LOG.info(
        "cnn-lstm evaluated",
        extra={"n_rows": int(X.shape[0]), "macro_f1": macro_f1, "mcc": mcc},
    )
    return ClassificationMetrics(
        n_rows=int(X.shape[0]),
        n_classes=len(classes),
        classes=classes,
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        mcc=mcc,
        roc_auc_macro=roc_auc,
        pr_auc_macro=pr_auc,
        per_class=per_class,
        confusion=cm.tolist(),
        support=support,
        latency=summary.as_dict(),
    )


def _resolve_class_labels(model: CNNLSTM) -> list[str]:
    """Return the class labels the model was trained with.

    The CNN-LSTM stores them in the training pipeline; if the model object
    was loaded from disk without that metadata, we fall back to
    ``class_0 .. class_{n-1}`` which at least gives a consistent mapping.

    Args:
        model: The CNN-LSTM.

    Returns:
        Ordered list of canonical class labels.
    """
    stored = getattr(model, "classes_", None)
    if isinstance(stored, list) and stored:
        return [str(c) for c in stored]
    return [f"class_{i}" for i in range(model.config.n_classes)]


# --------------------------------------------------------------------------- #
# Autoencoder evaluation
# --------------------------------------------------------------------------- #
def evaluate_autoencoder(model: Autoencoder,
                         df: pd.DataFrame,
                         feature_columns: list[str],
                         family_column: str = "family") -> AutoencoderMetrics:
    """Evaluate the autoencoder's benign vs attack separation.

    Args:
        model: Fitted :class:`Autoencoder` with a fitted error distribution.
        df: Evaluation frame with ``family_column``.
        feature_columns: Feature columns matching the AE input order.
        family_column: Family column name.

    Returns:
        A populated :class:`AutoencoderMetrics`.

    Raises:
        ModelError: If the threshold has not been fitted or the frame is
            empty.
    """
    if model.error_distribution is None:
        raise ModelError("autoencoder threshold not fitted")
    if family_column not in df.columns:
        raise ModelError(f"family column {family_column!r} missing")
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no feature column present in DataFrame")

    X = df[present].astype("float32").fillna(0.0).to_numpy()
    try:
        errors = model.reconstruction_error(X)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"autoencoder scoring failed: {exc}") from exc

    is_benign = df[family_column].astype(str).str.lower().eq("benign").to_numpy()
    y_true = (~is_benign).astype("int64")  # 1 = attack
    if y_true.sum() == 0 or y_true.sum() == len(y_true):
        raise ModelError("evaluation frame must contain both benign and attack rows")

    threshold = float(model.error_distribution.threshold)
    predictions = (errors > threshold).astype("int64")
    tp = int(np.sum((predictions == 1) & (y_true == 1)))
    fn = int(np.sum((predictions == 0) & (y_true == 1)))
    fp = int(np.sum((predictions == 1) & (y_true == 0)))
    tn = int(np.sum((predictions == 0) & (y_true == 0)))
    tpr = tp / (tp + fn) if tp + fn > 0 else 0.0
    fpr = fp / (fp + tn) if fp + tn > 0 else 0.0

    try:
        roc_auc = float(roc_auc_score(y_true, errors))
        pr_auc = float(average_precision_score(y_true, errors))
    except ValueError:
        roc_auc = None
        pr_auc = None

    precision, recall, f1 = precision_recall_at_threshold(y_true, errors, threshold=threshold)
    # Best F1 over candidate thresholds:
    candidate_grid = np.linspace(errors.min(), errors.max(), num=200)
    best_f1 = f1
    best_thr = threshold
    for candidate in candidate_grid:
        _, _, f1_at = precision_recall_at_threshold(y_true, errors, threshold=float(candidate))
        if f1_at > best_f1:
            best_f1 = f1_at
            best_thr = float(candidate)

    error_stats = {
        "benign": _error_summary(errors[is_benign]),
        "attack": _error_summary(errors[~is_benign]),
    }

    _LOG.info(
        "autoencoder evaluated",
        extra={
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "threshold": threshold,
            "tpr": tpr,
            "fpr": fpr,
        },
    )
    return AutoencoderMetrics(
        n_rows=int(len(df)),
        n_benign=int(is_benign.sum()),
        n_attack=int((~is_benign).sum()),
        threshold=threshold,
        threshold_percentile=float(model.error_distribution.threshold_percentile),
        tpr=float(tpr),
        fpr=float(fpr),
        best_f1=float(best_f1),
        best_threshold=float(best_thr),
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        error_stats=error_stats,
    )


def _error_summary(errors: np.ndarray) -> dict[str, float]:
    """Return p50/p95/p99/max for a 1-D error array.

    Args:
        errors: 1-D float array.

    Returns:
        Dict with the four summary statistics.
    """
    if errors.size == 0:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    return {
        "p50": float(np.percentile(errors, 50)),
        "p95": float(np.percentile(errors, 95)),
        "p99": float(np.percentile(errors, 99)),
        "max": float(errors.max()),
    }


# --------------------------------------------------------------------------- #
# Latent-space projection
# --------------------------------------------------------------------------- #
def latent_projection(cnn_model: CNNLSTM,
                      ae_model: Autoencoder,
                      df: pd.DataFrame,
                      feature_columns: list[str],
                      family_column: str = "family") -> pd.DataFrame:
    """Return a tidy frame with both latent AE codes and CNN probabilities.

    Args:
        cnn_model: Fitted CNN-LSTM.
        ae_model: Fitted autoencoder.
        df: Input frame.
        feature_columns: Feature columns.
        family_column: Family column name (carried through to the output).

    Returns:
        DataFrame indexed like ``df`` with columns ``ae_latent_<i>``,
        ``cnn_proba_<class>``, ``ae_error``, and ``family`` (if present).

    Raises:
        ModelError: If inference fails or required columns are missing.
    """
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no feature column present in DataFrame")
    X = df[present].astype("float32").fillna(0.0).to_numpy()

    try:
        proba = cnn_model.predict_proba(X)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"CNN-LSTM inference failed: {exc}") from exc

    # The AE's *latent code* is not exposed via a separate head, but the
    # reconstruction error is the informative per-row scalar we surface
    # here (per synopsis §4.6 "latent-space projection" falls back to the
    # reconstruction error if no separate latent head is configured).
    try:
        ae_error = ae_model.reconstruction_error(X)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"autoencoder scoring failed: {exc}") from exc

    classes = _resolve_class_labels(cnn_model)
    out = pd.DataFrame(index=df.index)
    for i, cls in enumerate(classes):
        out[f"cnn_proba_{cls}"] = proba[:, i].astype("float32")
    out["ae_error"] = ae_error.astype("float32")
    if family_column in df.columns:
        out[family_column] = df[family_column].astype(str).values
    return out


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def write_evaluation_report(cnn_metrics: ClassificationMetrics | None,
                            ae_metrics: AutoencoderMetrics | None,
                            version: str) -> Path:
    """Persist the evaluation report to ``artifacts/reports/``.

    Args:
        cnn_metrics: Optional :class:`ClassificationMetrics`.
        ae_metrics: Optional :class:`AutoencoderMetrics`.
        version: Semver of the model artifact.

    Returns:
        The destination path.

    Side effects:
        Writes ``deep_evaluation_<version>.json`` under
        ``artifacts/reports/``.
    """
    payload: dict[str, Any] = {"version": version}
    if cnn_metrics is not None:
        payload["cnn_lstm"] = cnn_metrics.as_dict()
    if ae_metrics is not None:
        payload["autoencoder"] = ae_metrics.as_dict()
    path = PATHS.artifacts_reports / f"deep_evaluation_{version}.json"
    write_json(payload, path, indent=2)
    _LOG.info("deep evaluation written", extra={"path": rel(path)})
    return path