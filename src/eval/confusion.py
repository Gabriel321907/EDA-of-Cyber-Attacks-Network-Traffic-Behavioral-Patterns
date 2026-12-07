# FILE: src/eval/confusion.py
"""Confusion-matrix rendering helpers for every model.

Provides three renderers that all consume the same
:class:`pandas.DataFrame` produced by
:func:`src.eval.metrics.confusion_matrix_frame`:

* :func:`plotly_confusion_matrix` — interactive Plotly heatmap with
  per-cell annotations (counts and row-normalised rates). Used by the
  dashboard's *Model Lab* page (07) and by the Prediction Console (08)
  when showing batch results.
* :func:`matplotlib_confusion_matrix` — static PNG for the PDF report
  and for archiving alongside model cards.
* :func:`summary_table` — per-class precision/recall/F1/support in a
  tidy DataFrame, derived from the same matrix.

Every function returns a value (a Plotly figure, a Matplotlib figure or a
DataFrame) so nothing is written to disk here. The caller decides where
to persist.

Synopsis objective served: §4.10 eval (confusion); dashboard page 07.

Side effects: none (no disk I/O).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("eval.confusion")


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ConfusionPayload:
    """Row- and column-normalised views of a confusion matrix.

    Attributes:
        counts: The raw counts DataFrame (index=actual, columns=predicted).
        row_normalised: Counts divided by the actual-class total.
        col_normalised: Counts divided by the predicted-class total.
        per_class: DataFrame with per-class ``precision``, ``recall``,
            ``f1``, ``support``.
        accuracy: Overall accuracy (trace / total).
        macro_f1: Macro F1 (unweighted mean of per-class F1).
        weighted_f1: Support-weighted F1.
        n_samples: Total number of samples.
    """

    counts: pd.DataFrame = field(default_factory=pd.DataFrame)
    row_normalised: pd.DataFrame = field(default_factory=pd.DataFrame)
    col_normalised: pd.DataFrame = field(default_factory=pd.DataFrame)
    per_class: pd.DataFrame = field(default_factory=pd.DataFrame)
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    n_samples: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with the counts matrix, per-class table and aggregate
            metrics.
        """
        return {
            "classes": list(self.counts.index),
            "counts": self.counts.to_numpy().tolist(),
            "per_class": self.per_class.reset_index().to_dict(orient="records"),
            "accuracy": float(self.accuracy),
            "macro_f1": float(self.macro_f1),
            "weighted_f1": float(self.weighted_f1),
            "n_samples": int(self.n_samples),
        }


# --------------------------------------------------------------------------- #
# Analytics
# --------------------------------------------------------------------------- #
def _payload(counts: pd.DataFrame) -> ConfusionPayload:
    """Derive normalised views and per-class metrics from a counts matrix.

    Args:
        counts: The confusion matrix DataFrame.

    Returns:
        A populated :class:`ConfusionPayload`.

    Raises:
        ModelError: If ``counts`` is empty or not square.
    """
    if counts.empty:
        raise ModelError("cannot analyse an empty confusion matrix")
    if counts.shape[0] != counts.shape[1]:
        raise ModelError(
            f"confusion matrix must be square; got shape {counts.shape}"
        )
    row_totals = counts.sum(axis=1).replace(0, np.nan).fillna(1)
    col_totals = counts.sum(axis=0).replace(0, np.nan).fillna(1)
    row_normalised = counts.div(row_totals, axis=0)
    col_normalised = counts.div(col_totals, axis=1)

    classes = list(counts.index)
    rows: list[dict[str, Any]] = []
    for cls in classes:
        tp = float(counts.loc[cls, cls])
        fp = float(counts[cls].sum() - tp)
        fn = float(counts.loc[cls].sum() - tp)
        support = float(counts.loc[cls].sum())
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
        rows.append(
            {
                "class": cls,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": int(support),
            }
        )
    per_class = pd.DataFrame(rows).set_index("class")
    total = float(counts.to_numpy().sum())
    trace = float(np.trace(counts.to_numpy()))
    accuracy = trace / total if total > 0 else 0.0
    macro_f1 = float(per_class["f1"].mean()) if not per_class.empty else 0.0
    if total > 0:
        weighted_f1 = float(
            (per_class["f1"] * per_class["support"]).sum() / total
        )
    else:
        weighted_f1 = 0.0
    return ConfusionPayload(
        counts=counts,
        row_normalised=row_normalised,
        col_normalised=col_normalised,
        per_class=per_class,
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        n_samples=int(total),
    )


def summary_table(counts: pd.DataFrame) -> pd.DataFrame:
    """Return a per-class precision/recall/F1/support table.

    Args:
        counts: The confusion matrix DataFrame.

    Returns:
        DataFrame indexed by class with columns ``precision``,
        ``recall``, ``f1``, ``support``.
    """
    return _payload(counts).per_class


# --------------------------------------------------------------------------- #
# Plotly renderer
# --------------------------------------------------------------------------- #
def plotly_confusion_matrix(counts: pd.DataFrame,
                            title: str = "Confusion matrix",
                            normalise: str = "row",
                            height: int | None = None) -> Any:
    """Render a confusion matrix as a Plotly heatmap.

    Args:
        counts: The confusion matrix DataFrame.
        title: Figure title.
        normalise: ``"row"`` (default), ``"col"``, or ``"none"`` — controls
            the colour scale. The annotation text always shows both the
            raw count and the row-normalised rate.
        height: Optional figure height in pixels.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        ModelError: If ``counts`` is empty or not square.
    """
    payload = _payload(counts)
    if normalise == "row":
        z = payload.row_normalised.to_numpy()
        colourbar_title = "Row-normalised"
    elif normalise == "col":
        z = payload.col_normalised.to_numpy()
        colourbar_title = "Column-normalised"
    else:
        z = payload.counts.to_numpy(dtype="float64")
        colourbar_title = "Count"

    classes = list(payload.counts.index)
    counts_np = payload.counts.to_numpy(dtype="int64")
    row_norm_np = payload.row_normalised.to_numpy()
    annotations: list[dict[str, Any]] = []
    for i, actual in enumerate(classes):
        for j, predicted in enumerate(classes):
            count = int(counts_np[i, j])
            rate = float(row_norm_np[i, j]) if counts_np[i, j] else 0.0
            annotations.append(
                {
                    "x": predicted,
                    "y": actual,
                    "text": f"{count}<br><sub>{rate:.1%}</sub>",
                    "showarrow": False,
                    "font": {"size": 10},
                }
            )

    try:
        import plotly.graph_objects as go
    except ImportError as exc:  # pragma: no cover
        raise ModelError("plotly is required for interactive confusion matrices") from exc

    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=classes,
            y=classes,
            colorscale="Blues",
            zmin=0.0,
            zmax=float(z.max()) if z.size else 1.0,
            colorbar={"title": colourbar_title},
            hovertemplate="actual=%{y}<br>predicted=%{x}<br>%{z:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis={"title": "Predicted", "side": "bottom"},
        yaxis={"title": "Actual", "autorange": "reversed"},
        height=int(height or max(400, 40 * len(classes) + 120)),
        template="plotly_white",
        annotations=annotations,
    )
    return fig


# --------------------------------------------------------------------------- #
# Matplotlib renderer
# --------------------------------------------------------------------------- #
def matplotlib_confusion_matrix(counts: pd.DataFrame,
                                title: str = "Confusion matrix",
                                figsize: tuple[float, float] | None = None) -> Any:
    """Render a confusion matrix as a static Matplotlib figure.

    Args:
        counts: The confusion matrix DataFrame.
        title: Figure title.
        figsize: Optional ``(width, height)`` in inches.

    Returns:
        A :class:`matplotlib.figure.Figure`.

    Raises:
        ModelError: If Matplotlib is unavailable or ``counts`` is invalid.
    """
    try:
        import matplotlib.pyplot as plt  # noqa: F401
        from matplotlib.figure import Figure
    except ImportError as exc:  # pragma: no cover
        raise ModelError("matplotlib is required for static confusion matrices") from exc

    payload = _payload(counts)
    n = len(payload.counts.index)
    side = float(figsize[0]) if figsize else max(4.0, 0.45 * n + 2.0)
    size = (side, side)
    fig = Figure(figsize=size, dpi=120)
    ax = fig.add_subplot(111)
    matrix = payload.counts.to_numpy(dtype="float64")
    im = ax.imshow(matrix, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    classes = list(payload.counts.index)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted", fontsize=9)
    ax.set_ylabel("Actual", fontsize=9)
    ax.set_title(title, fontsize=10)

    counts_np = payload.counts.to_numpy(dtype="int64")
    row_norm_np = payload.row_normalised.to_numpy()
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for i in range(n):
        for j in range(n):
            value = int(counts_np[i, j])
            rate = float(row_norm_np[i, j]) if value else 0.0
            colour = "white" if matrix[i, j] > threshold else "black"
            ax.text(
                j, i,
                f"{value}\n{rate:.0%}",
                ha="center", va="center", fontsize=6, color=colour,
            )
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- #
# Multi-model comparison helper
# --------------------------------------------------------------------------- #
def compare_confusions(confusions: dict[str, pd.DataFrame],
                       titles: dict[str, str] | None = None) -> dict[str, ConfusionPayload]:
    """Analyse multiple confusion matrices in one call.

    Args:
        confusions: Mapping ``model_name -> confusion DataFrame``.
        titles: Optional mapping ``model_name -> title`` (currently unused;
            accepted so callers can pass the same dict they use elsewhere).

    Returns:
        Mapping ``model_name -> ConfusionPayload``.
    """
    out: dict[str, ConfusionPayload] = {}
    for name, matrix in confusions.items():
        out[name] = _payload(matrix)
    return out