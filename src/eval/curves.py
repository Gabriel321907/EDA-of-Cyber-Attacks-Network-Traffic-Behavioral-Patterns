# FILE: src/eval/curves.py
"""Performance-curve builders shared by every model.

Produces ready-to-render Plotly traces for:

* :func:`roc_curves` — per-class one-vs-rest ROC curves + macro average.
* :func:`pr_curves` — per-class one-vs-rest precision-recall curves.
* :func:`calibration_curve` — reliability diagram with histogram of
  predicted probabilities.
* :func:`learning_curve_plot` — training/validation curve from a Keras
  History or an sklearn ``loss_curve_``.
* :func:`confusion_curve` — placeholder for the calibration-vs-score
  curve, intentionally separate from ROC/PR.

All figures are returned as Plotly ``Figure`` objects so the dashboard
can render them inline and the PDF report can save PNGs via the same
objects.

Synopsis objective served: §4.10 eval (curves); dashboard page 07.

Side effects: none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    precision_recall_curve,
    roc_curve,
)

from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("eval.curves")


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class CurvePoint:
    """One ``(x, y)`` point on a curve (used in JSON payloads).

    Attributes:
        x: X value.
        y: Y value.
    """

    x: float
    y: float


@dataclass
class CurveBundle:
    """A bundle of curves for one class or a whole model.

    Attributes:
        name: Label shown in the legend.
        x: List of X coordinates.
        y: List of Y coordinates.
        auc: Area under the curve (or ``None`` if undefined).
        extra: Optional metadata (e.g. threshold list for PR curves).
    """

    name: str = ""
    x: list[float] = field(default_factory=list)
    y: list[float] = field(default_factory=list)
    auc: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the curve bundle.
        """
        return {
            "name": self.name,
            "x": list(self.x),
            "y": list(self.y),
            "auc": (None if self.auc is None else float(self.auc)),
            "extra": dict(self.extra),
        }


# --------------------------------------------------------------------------- #
# ROC / PR
# --------------------------------------------------------------------------- #
def _binarise(y: np.ndarray, positive_class: int) -> np.ndarray:
    """Return a 0/1 vector where 1 = ``positive_class``.

    Args:
        y: Integer label vector.
        positive_class: Class index to treat as positive.

    Returns:
        ``uint8`` array.
    """
    return (np.asarray(y, dtype="int64") == int(positive_class)).astype("uint8")


def roc_curves(y_true: np.ndarray,
               probabilities: np.ndarray,
               classes: Sequence[str] | None = None) -> list[CurveBundle]:
    """One-vs-rest ROC curves per class plus the macro-average.

    Args:
        y_true: Integer label vector.
        probabilities: ``(n_rows, n_classes)`` posterior matrix.
        classes: Optional ordered class labels.

    Returns:
        List of :class:`CurveBundle` — one per class followed by a final
        ``macro-average`` bundle.

    Raises:
        ModelError: If input shapes disagree.
    """
    y = np.asarray(y_true, dtype="int64")
    proba = np.asarray(probabilities, dtype="float64")
    if proba.ndim != 2 or proba.shape[0] != y.shape[0]:
        raise ModelError(
            f"probabilities shape {proba.shape} incompatible with {y.shape[0]} rows"
        )
    n_classes = proba.shape[1]
    label_list = list(classes) if classes else [f"class_{i}" for i in range(n_classes)]
    if len(label_list) != n_classes:
        raise ModelError(
            f"classes length {len(label_list)} != probabilities columns {n_classes}"
        )
    out: list[CurveBundle] = []
    all_fpr: list[np.ndarray] = []
    all_tpr: list[np.ndarray] = []
    for i, name in enumerate(label_list):
        y_bin = _binarise(y, i)
        if y_bin.sum() == 0 or y_bin.sum() == y_bin.size:
            continue
        try:
            fpr, tpr, _ = roc_curve(y_bin, proba[:, i])
        except ValueError:
            continue
        score = float(auc(fpr, tpr))
        out.append(
            CurveBundle(
                name=str(name),
                x=[float(v) for v in fpr],
                y=[float(v) for v in tpr],
                auc=score,
            )
        )
        all_fpr.append(fpr)
        all_tpr.append(tpr)
    if all_fpr:
        grid = np.linspace(0.0, 1.0, 101)
        interpolated = np.zeros((len(all_tpr), grid.size))
        for i, tpr in enumerate(all_tpr):
            interpolated[i] = np.interp(grid, all_fpr[i], tpr)
        mean_tpr = interpolated.mean(axis=0)
        out.append(
            CurveBundle(
                name="macro-average",
                x=[float(v) for v in grid],
                y=[float(v) for v in mean_tpr],
                auc=float(auc(grid, mean_tpr)),
            )
        )
    return out


def pr_curves(y_true: np.ndarray,
              probabilities: np.ndarray,
              classes: Sequence[str] | None = None) -> list[CurveBundle]:
    """One-vs-rest precision-recall curves per class.

    Args:
        y_true: Integer label vector.
        probabilities: ``(n_rows, n_classes)`` posterior matrix.
        classes: Optional ordered class labels.

    Returns:
        List of :class:`CurveBundle` — one per class.

    Raises:
        ModelError: If input shapes disagree.
    """
    y = np.asarray(y_true, dtype="int64")
    proba = np.asarray(probabilities, dtype="float64")
    if proba.ndim != 2 or proba.shape[0] != y.shape[0]:
        raise ModelError(
            f"probabilities shape {proba.shape} incompatible with {y.shape[0]} rows"
        )
    n_classes = proba.shape[1]
    label_list = list(classes) if classes else [f"class_{i}" for i in range(n_classes)]
    out: list[CurveBundle] = []
    for i, name in enumerate(label_list):
        y_bin = _binarise(y, i)
        if y_bin.sum() == 0:
            continue
        try:
            precision, recall, _ = precision_recall_curve(y_bin, proba[:, i])
        except ValueError:
            continue
        score = float(auc(recall, precision))
        out.append(
            CurveBundle(
                name=str(name),
                x=[float(v) for v in recall],
                y=[float(v) for v in precision],
                auc=score,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def calibration_curve_data(y_true: np.ndarray,
                           probabilities: np.ndarray,
                           positive_class: int = 1,
                           n_bins: int = 15) -> dict[str, list[float]]:
    """Reliability-diagram data for binary calibration.

    Args:
        y_true: Integer label vector.
        probabilities: ``(n_rows, n_classes)`` posterior matrix (or
            ``(n_rows,)`` for binary).
        positive_class: Class index to treat as positive.
        n_bins: Number of probability bins.

    Returns:
        Dict with ``fraction_of_positives``, ``mean_predicted`` and
        ``bin_count`` lists.
    """
    y = np.asarray(y_true, dtype="int64")
    if probabilities.ndim == 1:
        y_bin = (y == int(positive_class)).astype(int)
        p_pos = np.asarray(probabilities, dtype="float64")
    else:
        y_bin = (y == int(positive_class)).astype(int)
        p_pos = np.asarray(probabilities, dtype="float64")[:, int(positive_class)]
    if p_pos.shape[0] != y_bin.shape[0]:
        raise ModelError("probabilities and y_true have different lengths")
    try:
        fraction_of_pos, mean_pred = calibration_curve(
            y_bin, p_pos, n_bins=int(n_bins), strategy="uniform",
        )
    except ValueError:
        return {
            "fraction_of_positives": [],
            "mean_predicted": [],
            "bin_count": [],
        }
    # Compute counts per bin.
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    bin_idx = np.clip(np.digitize(p_pos, edges[1:-1], right=False), 0, int(n_bins) - 1)
    counts = np.bincount(bin_idx, minlength=int(n_bins)).astype(int).tolist()
    # Reindex to the bins that appear in ``mean_pred`` (sklearn drops empty bins).
    occupied = [i for i in range(int(n_bins)) if counts[i] > 0]
    aligned_counts = [counts[i] for i in occupied[: len(mean_pred)]]
    return {
        "fraction_of_positives": [float(v) for v in fraction_of_pos],
        "mean_predicted": [float(v) for v in mean_pred],
        "bin_count": aligned_counts,
    }


# --------------------------------------------------------------------------- #
# Learning curves
# --------------------------------------------------------------------------- #
def _history_from_any(history: Any) -> dict[str, list[float]]:
    """Normalise a Keras History-like object into a dict of arrays.

    Args:
        history: Keras ``History``, a mapping, or an object with a
            ``history`` attribute (dict).

    Returns:
        Dict of metric -> list of floats.
    """
    if history is None:
        return {}
    if isinstance(history, Mapping):
        return {str(k): [float(v) for v in vals] for k, vals in history.items()}
    inner = getattr(history, "history", None)
    if isinstance(inner, Mapping):
        return {str(k): [float(v) for v in vals] for k, vals in inner.items()}
    return {}


def learning_curve_bundles(history: Any,
                           metrics: Sequence[str] = ("loss", "val_loss",
                                                     "accuracy", "val_accuracy")) -> list[CurveBundle]:
    """Build per-metric learning curves from a Keras History or dict.

    Args:
        history: Keras ``History`` object or plain dict.
        metrics: Metric names to include.

    Returns:
        List of :class:`CurveBundle` (one per present metric).
    """
    hist = _history_from_any(history)
    out: list[CurveBundle] = []
    for key in metrics:
        if key not in hist:
            continue
        values = hist[key]
        out.append(
            CurveBundle(
                name=str(key),
                x=[float(i + 1) for i in range(len(values))],
                y=[float(v) for v in values],
                auc=None,
            )
        )
    return out


def sklearn_loss_curve(loss_curve: Sequence[float]) -> CurveBundle:
    """Wrap an sklearn ``loss_curve_`` as a :class:`CurveBundle`.

    Args:
        loss_curve: Iterable of loss values per epoch.

    Returns:
        A :class:`CurveBundle` with ``x`` = epoch index + 1.
    """
    values = [float(v) for v in loss_curve]
    return CurveBundle(
        name="training loss",
        x=[float(i + 1) for i in range(len(values))],
        y=values,
        auc=None,
    )


# --------------------------------------------------------------------------- #
# Plotly renderers
# --------------------------------------------------------------------------- #
def _plotly_figure(title: str, x_title: str, y_title: str) -> Any:
    """Create an empty Plotly figure with sensible defaults.

    Args:
        title: Figure title.
        x_title: X-axis title.
        y_title: Y-axis title.

    Returns:
        A :class:`plotly.graph_objects.Figure`.

    Raises:
        ModelError: If Plotly is unavailable.
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover
        raise ModelError("plotly is required for curve rendering") from exc
    fig = go.Figure()
    fig.update_layout(
        title=title,
        xaxis={"title": x_title},
        yaxis={"title": y_title},
        template="plotly_white",
        legend={"title": "Class"},
    )
    return fig


def roc_figure(curves: Sequence[CurveBundle],
               title: str = "ROC curves") -> Any:
    """Render ROC curves as a Plotly figure.

    Args:
        curves: List of :class:`CurveBundle` produced by
            :func:`roc_curves`.
        title: Figure title.

    Returns:
        A Plotly figure.

    Raises:
        ModelError: If Plotly is unavailable.
    """
    fig = _plotly_figure(title, "False positive rate", "True positive rate")
    fig.add_shape(
        type="line", x0=0, x1=1, y0=0, y1=1,
        line={"dash": "dash", "color": "#5C7382", "width": 1},
    )
    for curve in curves:
        label = curve.name
        if curve.auc is not None:
            label = f"{label} (AUC={curve.auc:.3f})"
        fig.add_trace(
            {"x": curve.x, "y": curve.y, "mode": "lines", "name": label}
        )
    return fig


def pr_figure(curves: Sequence[CurveBundle],
              title: str = "Precision-recall curves") -> Any:
    """Render PR curves as a Plotly figure.

    Args:
        curves: List of :class:`CurveBundle` produced by
            :func:`pr_curves`.
        title: Figure title.

    Returns:
        A Plotly figure.
    """
    fig = _plotly_figure(title, "Recall", "Precision")
    for curve in curves:
        label = curve.name
        if curve.auc is not None:
            label = f"{label} (AUC={curve.auc:.3f})"
        fig.add_trace(
            {"x": curve.x, "y": curve.y, "mode": "lines", "name": label}
        )
    return fig


def calibration_figure(data: Mapping[str, Sequence[float]],
                       title: str = "Calibration (reliability) curve") -> Any:
    """Render a calibration curve with a histogram of predicted probabilities.

    Args:
        data: Output of :func:`calibration_curve_data`.
        title: Figure title.

    Returns:
        A Plotly figure.
    """
    try:
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover
        raise ModelError("plotly is required for curve rendering") from exc
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.7, 0.3], vertical_spacing=0.05,
        subplot_titles=("Reliability", "Predicted probability histogram"),
    )
    mean_pred = list(data.get("mean_predicted", []))
    frac_pos = list(data.get("fraction_of_positives", []))
    bin_count = list(data.get("bin_count", []))
    fig.add_trace(
        {"x": [0.0, 1.0], "y": [0.0, 1.0], "mode": "lines",
         "name": "perfectly calibrated",
         "line": {"dash": "dash", "color": "#5C7382"}},
        row=1, col=1,
    )
    if mean_pred:
        fig.add_trace(
            {"x": mean_pred, "y": frac_pos, "mode": "lines+markers",
             "name": "model"},
            row=1, col=1,
        )
    if mean_pred and bin_count:
        fig.add_trace(
            {"x": mean_pred, "y": bin_count, "type": "bar", "name": "count"},
            row=2, col=1,
        )
    fig.update_xaxes(title_text="Predicted probability", row=2, col=1)
    fig.update_yaxes(title_text="Fraction of positives", row=1, col=1)
    fig.update_yaxes(title_text="Rows", row=2, col=1)
    fig.update_layout(title=title, template="plotly_white", showlegend=True)
    return fig


def learning_curve_figure(bundles: Sequence[CurveBundle],
                          title: str = "Learning curves") -> Any:
    """Render learning curves as a Plotly figure.

    Args:
        bundles: List of :class:`CurveBundle` from
            :func:`learning_curve_bundles` or :func:`sklearn_loss_curve`.
        title: Figure title.

    Returns:
        A Plotly figure.
    """
    fig = _plotly_figure(title, "Epoch", "Value")
    for bundle in bundles:
        fig.add_trace(
            {"x": bundle.x, "y": bundle.y, "mode": "lines", "name": bundle.name}
        )
    return fig