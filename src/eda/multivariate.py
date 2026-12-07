# FILE: src/eda/multivariate.py
"""Multivariate EDA plots.

Provides:

* :func:`correlation_heatmap` — Spearman correlation heatmap with
  hierarchical clustering order (synopsis §4.3 "clustered correlation
  heatmap").
* :func:`clustermap_payload` — underlying linkage order so callers
  (dashboard, PDF) can redraw the heatmap from cached data without
  recomputing the clustering.
* :func:`run_multivariate` — high-level runner that generates and saves
  the required multivariate figures.

Every figure has an explanation key registered in
:mod:`dashboard.components.explainers` (key convention
``"multivariate.*"``).

Synopsis objective served: §4.3 EDA multivariate stage; dashboard page 04.

Side effects: writes PNG + HTML + JSON files under ``artifacts/figures/``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform

from src.eda.univariate import FigureRecord, _save_figure, _top_variance_features
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.multivariate")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class ClusterPayload:
    """Pre-computed clustering payload.

    Attributes:
        features: Ordered feature names (clustered order).
        correlation: Square correlation matrix as list-of-lists, aligned to
            ``features``.
        linkage: Linkage matrix as list-of-lists (flat).
        order: Original-order indices reordered by clustering.
        method: ``"average"`` linkage method used.
        distance: ``"correlation"`` (``1 - |spearman|``).
    """

    features: list[str] = field(default_factory=list)
    correlation: list[list[float]] = field(default_factory=list)
    linkage: list[list[float]] = field(default_factory=list)
    order: list[int] = field(default_factory=list)
    method: str = "average"
    distance: str = "correlation"

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the payload.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Clustering helpers
# --------------------------------------------------------------------------- #
def _cluster_order(corr: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Return features in hierarchical-clustered order.

    Args:
        corr: Square Spearman correlation matrix.

    Returns:
        Tuple ``(ordered_features, linkage_matrix)``. If clustering fails
        (e.g. fewer than 3 features), returns the input order and an empty
        linkage matrix.
    """
    features = list(corr.columns)
    n = len(features)
    if n < 3:
        return features, np.empty((0, 4))
    distance = 1.0 - corr.abs().to_numpy(dtype="float64", copy=False)
    np.fill_diagonal(distance, 0.0)
    distance = np.clip(distance, 0.0, 2.0)
    # Squareform expects a symmetric, zero-diagonal condensed matrix.
    try:
        condensed = squareform(distance, checks=False)
        linkage_matrix = linkage(condensed, method="average")
        order = leaves_list(linkage_matrix).tolist()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("clustering failed", extra={"error": str(exc)})
        return features, np.empty((0, 4))
    ordered = [features[i] for i in order]
    return ordered, linkage_matrix


def _prepare_corr(df: pd.DataFrame,
                  features: Iterable[str],
                  max_rows: int | None = 50_000,
                  random_state: int = 1337) -> pd.DataFrame:
    """Return the Spearman correlation matrix for ``features``.

    Args:
        df: Input DataFrame.
        features: Feature columns.
        max_rows: Optional subsample cap.
        random_state: Seed for subsample.

    Returns:
        Square DataFrame with NaNs replaced by 0.

    Raises:
        FeatureError: If no usable feature remains.
    """
    present = [f for f in features if f in df.columns and np.issubdtype(df[f].dtype, np.number)]
    if len(present) < 2:
        raise FeatureError("at least 2 numeric features required for correlation")
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)]
    corr = working[present].astype("float64").corr(method="spearman").fillna(0.0)
    return corr


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def correlation_heatmap(df: pd.DataFrame,
                        features: Iterable[str],
                        max_rows: int | None = 50_000,
                        random_state: int = 1337) -> tuple[go.Figure, ClusterPayload]:
    """Spearman correlation heatmap with clustered ordering.

    Args:
        df: Input DataFrame.
        features: Candidate features.
        max_rows: Optional subsample cap.
        random_state: Seed.

    Returns:
        Tuple ``(figure, payload)``. The payload carries the clustered
        correlation matrix so callers can re-render the figure from cached
        data.

    Raises:
        FeatureError: If the matrix cannot be computed.
    """
    corr = _prepare_corr(df, features, max_rows=max_rows, random_state=random_state)
    ordered, linkage_matrix = _cluster_order(corr)
    ordered_corr = corr.loc[ordered, ordered]

    fig = go.Figure(
        data=go.Heatmap(
            z=ordered_corr.to_numpy(),
            x=ordered,
            y=ordered,
            colorscale="RdBu",
            zmin=-1.0,
            zmax=1.0,
            colorbar={"title": "Spearman ρ"},
            hovertemplate="%{y} ↔ %{x}<br>ρ = %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Spearman correlation — clustered",
        template="plotly_white",
        xaxis={"tickangle": -45, "side": "bottom"},
        yaxis={"autorange": "reversed"},
        height=max(600, 18 * len(ordered)),
        width=max(700, 18 * len(ordered)),
    )
    payload = ClusterPayload(
        features=ordered,
        correlation=ordered_corr.to_numpy().tolist(),
        linkage=linkage_matrix.tolist() if linkage_matrix.size else [],
        order=[corr.columns.get_loc(f) for f in ordered],
    )
    return fig, payload


def dendrogram_figure(payload: ClusterPayload) -> go.Figure:
    """Render the dendrogram underlying the clustered heatmap.

    Args:
        payload: A :class:`ClusterPayload` with a non-empty ``linkage``
            and ``features``.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If the payload has no linkage information.
    """
    if not payload.linkage:
        raise FeatureError("payload has no linkage; cannot draw dendrogram")
    linkage_array = np.array(payload.linkage, dtype="float64")
    try:
        info = dendrogram(linkage_array, no_plot=True,
                          labels=list(payload.features))
    except Exception as exc:  # noqa: BLE001
        raise FeatureError(f"dendrogram failed: {exc}") from exc

    icoord = np.array(info["icoord"])
    dcoord = np.array(info["dcoord"])

    fig = go.Figure()
    for xs, ys in zip(icoord, dcoord):
        fig.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines",
                line={"color": "#31485A", "width": 1.5},
                hoverinfo="skip",
                showlegend=False,
            )
        )
    # Replace leaf x-positions with feature names for readability.
    n_leaves = len(payload.features)
    tickvals = [5 + 10 * i for i in range(n_leaves)]
    ticktext = list(info.get("ivl", payload.features))
    fig.update_layout(
        title="Feature cluster dendrogram",
        template="plotly_white",
        xaxis={"tickvals": tickvals, "ticktext": ticktext, "tickangle": -45},
        yaxis={"title": "Distance (1 − |ρ|)"},
        showlegend=False,
        height=420,
    )
    return fig


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_multivariate(df: pd.DataFrame,
                     features: Sequence[str] | None = None,
                     max_features: int = 40,
                     out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the multivariate figure suite.

    Args:
        df: Input DataFrame post-cleaning.
        features: Optional feature subset. Defaults to the top-``max_features``
            by variance.
        max_features: Cap on the number of features rendered in the heatmap
            (heatmap legibility degrades quickly past ~40).
        out_dir: Override the output directory.

    Returns:
        List of :class:`FigureRecord`.

    Side effects:
        Writes PNG + HTML + JSON under ``artifacts/figures/``.

    Raises:
        FeatureError: If no numeric feature is available.
    """
    numeric = [
        c for c in df.columns
        if c not in {"label", "family"} and np.issubdtype(df[c].dtype, np.number)
    ]
    if features is None:
        if not numeric:
            raise FeatureError("no numeric features available for multivariate EDA")
        features = _top_variance_features(df, numeric, max_features)
    features = [f for f in features if f in df.columns]
    if len(features) < 2:
        raise FeatureError("at least 2 numeric features needed for multivariate EDA")

    records: list[FigureRecord] = []
    with Timer("eda.multivariate") as t:
        heatmap_fig, payload = correlation_heatmap(df, features)
        records.append(
            _save_figure(
                heatmap_fig,
                figure_id="multivariate_correlation_heatmap",
                title="Spearman correlation — clustered",
                objective="§4.3 Multivariate clustered correlation heatmap",
                explainer_key="multivariate.correlation_heatmap",
                extra={
                    "n_features": len(payload.features),
                    "n_rows_sampled": int(min(len(df), 50_000)),
                },
                out_dir=out_dir,
            )
        )
        if payload.linkage:
            try:
                dendro = dendrogram_figure(payload)
                records.append(
                    _save_figure(
                        dendro,
                        figure_id="multivariate_dendrogram",
                        title="Feature cluster dendrogram",
                        objective="§4.3 Multivariate hierarchical clustering",
                        explainer_key="multivariate.dendrogram",
                        extra={"n_features": len(payload.features)},
                        out_dir=out_dir,
                    )
                )
            except FeatureError as exc:
                _LOG.warning("dendrogram skipped", extra={"error": str(exc)})
        # Always persist the cluster payload so the dashboard can re-draw
        # without recomputing.
        from config.paths import PATHS
        from src.utils.io import write_json

        write_json(
            payload.as_dict(),
            PATHS.artifacts_figures / "multivariate_correlation_payload.json",
            indent=2,
        )
    _LOG.info(
        "multivariate figures written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records