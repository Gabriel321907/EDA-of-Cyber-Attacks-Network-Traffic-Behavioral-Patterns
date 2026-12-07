# FILE: src/eda/bivariate.py
"""Bivariate EDA plots.

Provides:

* :func:`scatter_by_family` — 2-D scatter of two numeric features coloured
  by family (or by label). Uses WebGL (``go.Scattergl``) so it stays fast
  on tens of thousands of points.
* :func:`violin_by_family` — one violin per family for a given feature.
* :func:`pairwise_sample` — a small SPLOM (scatter-matrix) on a sampled
  subset of the frame, useful for eyeballing the strongest MI features.
* :func:`run_bivariate` — high-level runner that generates and saves every
  required bivariate figure.

Every figure produced here has an explanation key registered in
:mod:`dashboard.components.explainers` so the dashboard can render an
"About this chart" panel and the PDF report can embed a caption.

Synopsis objective served: §4.3 EDA bivariate stage; dashboard page 03.

Side effects: writes PNG + HTML + JSON under ``artifacts/figures/``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.eda.univariate import (
    FigureRecord,
    _save_figure,
    _top_variance_features,
)  # shared helpers
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.bivariate")


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def scatter_by_family(df: pd.DataFrame,
                      feature_x: str,
                      feature_y: str,
                      color_by: str = "family",
                      max_points: int = 20_000,
                      random_state: int = 1337,
                      opacity: float = 0.55) -> go.Figure:
    """WebGL scatter of ``feature_x`` vs ``feature_y`` coloured by class.

    Args:
        df: Input DataFrame.
        feature_x: X-axis numeric column.
        feature_y: Y-axis numeric column.
        color_by: Column used for colouring (``family`` or ``label``).
        max_points: Deterministic subsample cap.
        random_state: Seed for subsample.
        opacity: Marker opacity.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing.
    """
    for column in (feature_x, feature_y, color_by):
        if column not in df.columns:
            raise FeatureError(f"missing column {column!r} for scatter")
    working = df
    if len(df) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_points, replace=False)
        working = df.loc[np.sort(idx)]

    fig = go.Figure()
    for family, group in working.groupby(color_by, sort=True):
        fig.add_trace(
            go.Scattergl(
                x=group[feature_x],
                y=group[feature_y],
                mode="markers",
                name=str(family),
                marker={"size": 4, "opacity": opacity},
                hovertemplate=(
                    f"{feature_x}=%{{x:.4g}}<br>"
                    f"{feature_y}=%{{y:.4g}}<br>"
                    f"{color_by}=%{{fullData.name}}<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        xaxis_title=feature_x,
        yaxis_title=feature_y,
        legend_title_text=color_by.capitalize(),
        template="plotly_white",
    )
    return fig


def violin_by_family(df: pd.DataFrame,
                     feature: str,
                     family_column: str = "family",
                     max_points: int = 20_000,
                     random_state: int = 1337) -> go.Figure:
    """One violin per family for ``feature``.

    Args:
        df: Input DataFrame.
        feature: Numeric column.
        family_column: Family column.
        max_points: Subsample cap.
        random_state: Seed.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing.
    """
    if feature not in df.columns or family_column not in df.columns:
        raise FeatureError(f"missing columns for violin: {feature!r}, {family_column!r}")
    working = df
    if len(df) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_points, replace=False)
        working = df.loc[np.sort(idx)]
    fig = px.violin(
        working,
        x=family_column,
        y=feature,
        color=family_column,
        box=True,
        points=False,
        labels={family_column: "Family", feature: feature},
    )
    fig.update_layout(
        yaxis_title=feature,
        xaxis_title="Family",
        showlegend=False,
        template="plotly_white",
    )
    return fig


def pairwise_sample(df: pd.DataFrame,
                    features: Sequence[str],
                    color_by: str = "family",
                    max_points: int = 3_000,
                    random_state: int = 1337) -> go.Figure:
    """Small SPLOM (scatter matrix) on a sampled subset of ``df``.

    Args:
        df: Input DataFrame.
        features: Feature columns (typically 3–5).
        color_by: Column used for colouring.
        max_points: Deterministic sample cap (SPLOM is O(n × p²)).
        random_state: Seed.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing or fewer than two
            features are available.
    """
    present = [f for f in features if f in df.columns]
    if len(present) < 2:
        raise FeatureError("SPLOM needs at least 2 features")
    if color_by not in df.columns:
        raise FeatureError(f"color column {color_by!r} not present")
    working = df
    if len(df) > max_points:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_points, replace=False)
        working = df.loc[np.sort(idx)]
    fig = px.scatter_matrix(
        working,
        dimensions=present,
        color=color_by,
        labels={c: c for c in present},
        opacity=0.55,
    )
    fig.update_traces(diagonal_visible=False, showupperhalf=False,
                      marker={"size": 3})
    fig.update_layout(
        template="plotly_white",
        height=200 + 220 * len(present),
        title="Pairwise feature scatter (sampled)",
    )
    return fig


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def _top_mi_pairs(mi_scores: dict[str, float], limit: int = 3) -> list[tuple[str, str]]:
    """Return the top-``limit`` feature pairs by summed MI.

    Args:
        mi_scores: Mapping ``feature -> MI score``.
        limit: Maximum number of pairs to return.

    Returns:
        List of ``(feature_a, feature_b)`` tuples ordered by MI sum
        descending. Empty if fewer than two features exist.
    """
    ordered = sorted(mi_scores.items(), key=lambda kv: -float(kv[1]))
    if len(ordered) < 2:
        return []
    pairs: list[tuple[str, str]] = []
    for i in range(min(limit, len(ordered) - 1)):
        pairs.append((ordered[i][0], ordered[i + 1][0]))
    return pairs


def run_bivariate(df: pd.DataFrame,
                  features: Sequence[str] | None = None,
                  family_column: str = "family",
                  mi_scores: dict[str, float] | None = None,
                  out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the full bivariate figure suite.

    Args:
        df: Input DataFrame post-cleaning.
        features: Candidate features. Defaults to highest-variance numeric
            columns up to 5.
        family_column: Family column name.
        mi_scores: Optional MI scores used to pick the scatter pairs.
        out_dir: Override the output directory.

    Returns:
        List of :class:`FigureRecord`.

    Side effects:
        Writes PNG + HTML + JSON files under ``artifacts/figures/``.

    Raises:
        FeatureError: If no numeric feature is available.
    """
    numeric = [
        c for c in df.columns
        if c not in {"label", "family"} and np.issubdtype(df[c].dtype, np.number)
    ]
    if features is None:
        if not numeric:
            raise FeatureError("no numeric features available for bivariate EDA")
        features = _top_variance_features(df, numeric, 5)
    features = [f for f in features if f in df.columns]
    if not features:
        raise FeatureError("no bivariate features present in DataFrame")

    records: list[FigureRecord] = []
    with Timer("eda.bivariate") as t:
        # Scatter pairs — prefer the highest-MI pairs when available.
        pairs = _top_mi_pairs(mi_scores, limit=3) if mi_scores else []
        if not pairs and len(features) >= 2:
            pairs = [(features[0], features[1])]
        for feature_x, feature_y in pairs:
            if feature_x not in df.columns or feature_y not in df.columns:
                continue
            fig = scatter_by_family(df, feature_x, feature_y, color_by=family_column)
            records.append(
                _save_figure(
                    fig,
                    figure_id=f"bivariate_scatter_{feature_x}_vs_{feature_y}",
                    title=f"{feature_x} vs {feature_y} — coloured by family",
                    objective="§4.3 Bivariate scatter of top-MI feature pairs",
                    explainer_key=f"bivariate.scatter.{feature_x}.{feature_y}",
                    extra={"x": feature_x, "y": feature_y},
                    out_dir=out_dir,
                )
            )

        # Violins for top-variance features.
        for feature in features[:4]:
            fig = violin_by_family(df, feature, family_column=family_column)
            records.append(
                _save_figure(
                    fig,
                    figure_id=f"bivariate_violin_{feature}",
                    title=f"{feature} distribution per family (violin)",
                    objective="§4.3 Bivariate distribution per family",
                    explainer_key=f"bivariate.violin.{feature}",
                    extra={"feature": feature},
                    out_dir=out_dir,
                )
            )

        # Small SPLOM on the top 4 features.
        if len(features) >= 3:
            splom_features = features[: min(4, len(features))]
            try:
                splom = pairwise_sample(df, splom_features, color_by=family_column)
                records.append(
                    _save_figure(
                        splom,
                        figure_id="bivariate_splom_top_features",
                        title="Pairwise feature scatter (top features, sampled)",
                        objective="§4.3 Bivariate scatter-matrix",
                        explainer_key="bivariate.splom",
                        extra={"features": list(splom_features)},
                        out_dir=out_dir,
                    )
                )
            except FeatureError as exc:
                _LOG.warning("SPLOM skipped", extra={"error": str(exc)})
    _LOG.info(
        "bivariate figures written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records