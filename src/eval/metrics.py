# FILE: src/eval/metrics.py
"""Canonical metric computation for every model.

Every model stage (NLP, deep, ANN, hybrid) computes metrics through this
module so that reports, the API and the dashboard all show the *same*
numbers. Each function accepts a label vector and (where appropriate) a
posterior matrix or hard prediction vector.

Metrics provided:

* :func:`classification_metrics` — accuracy, balanced accuracy, macro and
  weighted precision/recall/F1, MCC, per-class support and full
  ``classification_report``.
* :func:`multi_class_roc_auc` — macro one-vs-rest ROC-AUC (returns
  ``None`` if a class has no positives or only positives).
* :func:`multi_class_pr_auc` — macro one-vs-rest PR-AUC.
* :func:`precision_recall_at_threshold` — binary precision/recall/F1 at a
  given threshold for anomaly scores.
* :func:`confusion_matrix_frame` — a labelled ``DataFrame`` confusion
  matrix suitable for the dashboard.
* :func:`latency_benchmark` — p50/p95/p99/mean/max latency for a
  callable.

All functions are deterministic and free of side effects.

Synopsis objective served: §4.10 eval (metrics); dashboard page 07.

Side effects: none.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.utils.logger import get_logger
from src.utils.timer import LatencySummary, summarise_latency
from src.utils.validate import ModelError

_LOG = get_logger("eval.metrics")


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ClassificationMetrics:
    """Full classification metrics bundle.

    Attributes:
        n_samples: Number of evaluated rows.
        n_classes: Number of classes.
        classes: Ordered class labels.
        accuracy: Top-1 accuracy.
        balanced_accuracy: Macro-averaged recall.
        macro_precision: Macro precision.
        macro_recall: Macro recall.
        macro_f1: Macro F1.
        weighted_precision: Support-weighted precision.
        weighted_recall: Support-weighted recall.
        weighted_f1: Support-weighted F1.
        mcc: Matthews correlation coefficient.
        roc_auc_macro: Macro one-vs-rest ROC-AUC, or ``None``.
        pr_auc_macro: Macro one-vs-rest PR-AUC, or ``None``.
        support: Mapping ``class -> support``.
        per_class: ``classification_report(output_dict=True)``.
        confusion: ``n_classes × n_classes`` confusion matrix as lists.
    """

    n_samples: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    macro_precision: float = 0.0
    macro_recall: float = 0.0
    macro_f1: float = 0.0
    weighted_precision: float = 0.0
    weighted_recall: float = 0.0
    weighted_f1: float = 0.0
    mcc: float = 0.0
    roc_auc_macro: float | None = None
    pr_auc_macro: float | None = None
    support: dict[str, int] = field(default_factory=dict)
    per_class: dict[str, Any] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Classification metrics
# --------------------------------------------------------------------------- #
def classification_metrics(y_true: Sequence[str] | np.ndarray,
                           y_pred: Sequence[str] | np.ndarray,
                           probabilities: np.ndarray | None = None,
                           classes: Sequence[str] | None = None) -> ClassificationMetrics:
    """Compute the full classification-metrics bundle.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels (hard decisions).
        probabilities: Optional ``(n_rows, n_classes)`` posterior matrix.
            Required for ROC-AUC / PR-AUC.
        classes: Optional ordered class list. When omitted, the sorted
            unique labels from ``y_true`` are used.

    Returns:
        A populated :class:`ClassificationMetrics`.

    Raises:
        ModelError: If input shapes disagree.
    """
    y_true_arr = np.asarray(list(y_true), dtype=object)
    y_pred_arr = np.asarray(list(y_pred), dtype=object)
    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ModelError(
            f"y_true length {y_true_arr.shape[0]} != y_pred length {y_pred_arr.shape[0]}"
        )
    if y_true_arr.size == 0:
        raise ModelError("cannot compute metrics on an empty label vector")

    class_list = list(classes) if classes is not None else sorted(
        set(y_true_arr.tolist()) | set(y_pred_arr.tolist())
    )
    class_to_idx = {c: i for i, c in enumerate(class_list)}
    try:
        y_true_idx = np.array([class_to_idx[v] for v in y_true_arr], dtype=int)
        y_pred_idx = np.array([class_to_idx.get(v, 0) for v in y_pred_arr], dtype=int)
    except KeyError as exc:
        raise ModelError(f"label {exc} not in class list {class_list}") from exc

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, labels=list(range(len(class_list))),
        average=None, zero_division=0,
    )
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, average="macro", zero_division=0,
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true_idx, y_pred_idx, average="weighted", zero_division=0,
    )
    try:
        per_class = classification_report(
            y_true_idx, y_pred_idx,
            labels=list(range(len(class_list))),
            target_names=class_list,
            output_dict=True,
            zero_division=0,
        )
    except Exception as exc:
        import logging
        logging.getLogger("eval.metrics").warning(f"classification_report failed: {exc}")
        per_class = {c: {"precision": 0, "recall": 0, "f1-score": 0, "support": 0} for c in class_list}
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(class_list))))
    support_map = {cls: int(s) for cls, s in zip(class_list, support)}

    roc_auc: float | None = None
    pr_auc: float | None = None
    if probabilities is not None:
        proba_arr = np.asarray(probabilities, dtype="float64")
        if proba_arr.ndim != 2 or proba_arr.shape[0] != y_true_arr.shape[0]:
            raise ModelError(
                f"probabilities shape {proba_arr.shape} incompatible with {y_true_arr.shape[0]} rows"
            )
        if proba_arr.shape[1] != len(class_list):
            # Align columns by class list; if the vectorizer/classifier
            # exposes a different width we require the caller to align.
            raise ModelError(
                f"probabilities has {proba_arr.shape[1]} columns; expected {len(class_list)}"
            )
        roc_auc = multi_class_roc_auc(y_true_idx, proba_arr, num_classes=len(class_list))
        pr_auc = multi_class_pr_auc(y_true_idx, proba_arr, num_classes=len(class_list))

    return ClassificationMetrics(
        n_samples=int(y_true_arr.shape[0]),
        n_classes=len(class_list),
        classes=class_list,
        accuracy=float(accuracy_score(y_true_idx, y_pred_idx)),
        balanced_accuracy=float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        macro_precision=float(macro_p),
        macro_recall=float(macro_r),
        macro_f1=float(macro_f1),
        weighted_precision=float(weighted_p),
        weighted_recall=float(weighted_r),
        weighted_f1=float(weighted_f1),
        mcc=float(matthews_corrcoef(y_true_idx, y_pred_idx)),
        roc_auc_macro=roc_auc,
        pr_auc_macro=pr_auc,
        support=support_map,
        per_class=per_class,
        confusion=cm.tolist(),
    )


def multi_class_roc_auc(y_true: np.ndarray,
                        probabilities: np.ndarray,
                        num_classes: int | None = None) -> float | None:
    """Compute macro one-vs-rest ROC-AUC.

    Args:
        y_true: Integer label vector.
        probabilities: ``(n_rows, n_classes)`` posterior matrix.
        num_classes: Optional number of classes; inferred from
            ``probabilities.shape[1]`` when omitted.

    Returns:
        Macro ROC-AUC, or ``None`` when any class has only one label
        present (undefined ROC-AUC).
    """
    arr = np.asarray(probabilities, dtype="float64")
    y = np.asarray(y_true, dtype="int64")
    if arr.ndim != 2 or y.shape[0] != arr.shape[0]:
        return None
    n_classes = int(num_classes or arr.shape[1])
    try:
        return float(
            roc_auc_score(
                y, arr, multi_class="ovr", average="macro",
                labels=list(range(n_classes)),
            )
        )
    except ValueError:
        return None


def multi_class_pr_auc(y_true: np.ndarray,
                       probabilities: np.ndarray,
                       num_classes: int | None = None) -> float | None:
    """Compute macro one-vs-rest PR-AUC.

    Args:
        y_true: Integer label vector.
        probabilities: ``(n_rows, n_classes)`` posterior matrix.
        num_classes: Optional number of classes.

    Returns:
        Macro PR-AUC, or ``None`` if it cannot be computed.
    """
    arr = np.asarray(probabilities, dtype="float64")
    y = np.asarray(y_true, dtype="int64")
    if arr.ndim != 2 or y.shape[0] != arr.shape[0]:
        return None
    n_classes = int(num_classes or arr.shape[1])
    try:
        return float(
            average_precision_score(
                pd.get_dummies(y).reindex(columns=list(range(n_classes)),
                                           fill_value=0).to_numpy(),
                arr, average="macro",
            )
        )
    except (ValueError, TypeError):
        return None


# --------------------------------------------------------------------------- #
# Binary precision / recall / F1 at threshold
# --------------------------------------------------------------------------- #
def precision_recall_at_threshold(y_true: np.ndarray,
                                  scores: np.ndarray,
                                  threshold: float) -> tuple[float, float, float]:
    """Compute precision/recall/F1 for a binary decision at ``threshold``.

    Args:
        y_true: Binary label vector (1 = positive).
        scores: Continuous scores where higher = more positive.
        threshold: Decision threshold; predictions are
            ``scores >= threshold``.

    Returns:
        Tuple ``(precision, recall, f1)``. All zeros if the positive class
        is absent.
    """
    y = np.asarray(y_true, dtype=int).reshape(-1)
    s = np.asarray(scores, dtype="float64").reshape(-1)
    if y.shape[0] != s.shape[0]:
        raise ModelError(
            f"y_true length {y.shape[0]} != scores length {s.shape[0]}"
        )
    preds = (s >= float(threshold)).astype(int)
    tp = int(np.sum((preds == 1) & (y == 1)))
    fp = int(np.sum((preds == 1) & (y == 0)))
    fn = int(np.sum((preds == 0) & (y == 1)))
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
    return float(precision), float(recall), float(f1)


# --------------------------------------------------------------------------- #
# Confusion matrix as a DataFrame
# --------------------------------------------------------------------------- #
def confusion_matrix_frame(y_true: Sequence[str] | np.ndarray,
                           y_pred: Sequence[str] | np.ndarray,
                           classes: Sequence[str] | None = None) -> pd.DataFrame:
    """Return a labelled confusion matrix as a DataFrame.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        classes: Optional ordered classes. Defaults to the sorted union of
            observed labels.

    Returns:
        DataFrame with one row/column per class, index named ``actual``,
        columns named ``predicted``.

    Raises:
        ModelError: If input shapes disagree.
    """
    y_true_arr = np.asarray(list(y_true), dtype=object)
    y_pred_arr = np.asarray(list(y_pred), dtype=object)
    if y_true_arr.shape[0] != y_pred_arr.shape[0]:
        raise ModelError("y_true and y_pred must be the same length")
    class_list = list(classes) if classes is not None else sorted(
        set(y_true_arr.tolist()) | set(y_pred_arr.tolist())
    )
    mapping = {c: i for i, c in enumerate(class_list)}
    y_true_idx = np.array([mapping.get(v, 0) for v in y_true_arr], dtype=int)
    y_pred_idx = np.array([mapping.get(v, 0) for v in y_pred_arr], dtype=int)
    cm = confusion_matrix(y_true_idx, y_pred_idx, labels=list(range(len(class_list))))
    df = pd.DataFrame(cm, index=class_list, columns=class_list)
    df.index.name = "actual"
    df.columns.name = "predicted"
    return df


# --------------------------------------------------------------------------- #
# Latency benchmarking
# --------------------------------------------------------------------------- #
def latency_benchmark(fn: Callable[[], Any],
                      iters: int = 100,
                      warmup: int = 5) -> LatencySummary:
    """Benchmark ``fn`` and return latency percentiles in milliseconds.

    Args:
        fn: Callable to benchmark.
        iters: Number of measured iterations.
        warmup: Number of un-measured iterations executed first.

    Returns:
        A :class:`~src.utils.timer.LatencySummary` in **seconds**.

    Raises:
        ModelError: If ``iters`` is not positive.
    """
    if iters <= 0:
        raise ModelError("iters must be positive")
    import time

    for _ in range(max(0, int(warmup))):
        fn()
    samples: list[float] = []
    for _ in range(int(iters)):
        t0 = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - t0)
    return summarise_latency(samples)


def latency_to_ms(summary: LatencySummary) -> dict[str, float]:
    """Return a latency summary converted to milliseconds.

    Args:
        summary: The :class:`LatencySummary` (in seconds).

    Returns:
        Dict with ``p50``, ``p95``, ``p99``, ``mean`` and ``max`` in
        milliseconds.
    """
    return {
        "p50_ms": float(summary.p50 * 1000.0),
        "p95_ms": float(summary.p95 * 1000.0),
        "p99_ms": float(summary.p99 * 1000.0),
        "mean_ms": float(summary.mean * 1000.0),
        "max_ms": float(summary.max * 1000.0),
    }