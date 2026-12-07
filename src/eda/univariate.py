# FILE: src/eda/univariate.py
"""Univariate EDA plots.

Provides two families of functions:

* Figure factories (`histogram_by_family`, `kde_by_family`,
  `boxplot_top_variance`) that return Plotly figures.
* A high-level `run_univariate` entry that generates every required
  univariate plot, saves PNG + HTML to `artifacts/figures/`, and returns a
  list of `FigureRecord` describing each figure (id, title, explanation
  key, files).

Explanations ("what is this chart, what does it show, why does it matter")
live in :mod:`dashboard.components.explainers` under stable keys, so the
same explanation shows up in the dashboard, the PNG caption, and the PDF
report. The key convention here is:

    ``"univariate.histogram.<feature>"``
    ``"univariate.kde.<feature>"``
    ``"univariate.boxplot.top_variance"``

Synopsis objective served: §4.3 EDA — univariate histograms / KDE per
family, boxplots of the top-20-variance features; dashboard page 03.
User requirement: every chart has an explanation, either inline or via a
button.

Side effects: writes PNG + HTML files under `artifacts/figures/`.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio

from config.paths import PATHS, rel
from src.utils.io import write_text
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.univariate")


def _sample_rows(df: pd.DataFrame,
                 max_rows: int = 50_000,
                 random_state: int = 1337) -> pd.DataFrame:
    """Return a deterministic row sample when a frame exceeds the plot budget."""
    if len(df) <= max_rows:
        return df
    rng = np.random.default_rng(random_state)
    positions = np.sort(rng.choice(len(df), size=max_rows, replace=False))
    return df.iloc[positions]


def _top_variance_features(df: pd.DataFrame,
                           features: Iterable[str],
                           top_n: int,
                           max_rows: int = 50_000) -> list[str]:
    """Rank numeric features by variance on a bounded deterministic sample."""
    present = [
        feature for feature in features
        if feature in df.columns and np.issubdtype(df[feature].dtype, np.number)
    ]
    if not present:
        return []
    sample = _sample_rows(df[present], max_rows=max_rows)
    variances = sample.var(numeric_only=True).sort_values(ascending=False)
    return list(variances.head(int(top_n)).index)


# --------------------------------------------------------------------------- #
# Figure record
# --------------------------------------------------------------------------- #
@dataclass
class FigureRecord:
    """One generated EDA figure.

    Attributes:
        figure_id: Stable identifier (also used as filename stem).
        title: Human title shown in the dashboard.
        explainer_key: Key into the chart-explanation registry
            (``dashboard.components.explainers``).
        png_path: Repo-relative PNG path.
        html_path: Repo-relative HTML path.
        objective: One-line statement of the synopsis objective satisfied.
        fig_json_path: Repo-relative JSON (Plotly figure spec) path.
        extra: Optional metadata (row counts, feature names, etc.).
    """

    figure_id: str
    title: str
    explainer_key: str
    png_path: str
    html_path: str
    objective: str
    fig_json_path: str = ""
    extra: dict[str, object] = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the record.

        Returns:
            Dict of all fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Filename helpers
# --------------------------------------------------------------------------- #
_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _slug(text: str) -> str:
    """Return a filesystem-safe slug.

    Args:
        text: Arbitrary text (usually a figure id).

    Returns:
        Safe string with unsafe characters replaced by underscores.
    """
    cleaned = _UNSAFE.sub("_", text.strip())
    return cleaned or "figure"


def _save_figure(fig: go.Figure,
                 figure_id: str,
                 title: str,
                 objective: str,
                 explainer_key: str,
                 extra: dict[str, object] | None = None,
                 out_dir: Path | None = None) -> FigureRecord:
    """Persist a Plotly figure to PNG + HTML + JSON.

    Args:
        fig: The Plotly figure.
        figure_id: Stable identifier.
        title: Figure title.
        objective: Synopsis objective string.
        explainer_key: Key into the chart-explanation registry.
        extra: Optional metadata to store in the record.
        out_dir: Override the output directory.

    Returns:
        A populated :class:`FigureRecord`.

    Side effects:
        Writes ``<id>.png``, ``<id>.html`` and ``<id>.json`` under
        ``artifacts/figures/`` (or ``out_dir``).
    """
    directory = out_dir or PATHS.artifacts_figures
    directory.mkdir(parents=True, exist_ok=True)
    stem = _slug(figure_id)
    png_path = directory / f"{stem}.png"
    html_path = directory / f"{stem}.html"
    json_path = directory / f"{stem}.json"

    fig.update_layout(title=title, template="plotly_white")
    try:
        fig.write_image(str(png_path), scale=2, width=1280, height=720)
    except Exception as exc:  # noqa: BLE001 - kaleido may be missing
        _LOG.warning(
            "PNG export failed (is kaleido installed?)",
            extra={"figure": stem, "error": str(exc)},
        )
    html = pio.to_html(fig, include_plotlyjs="cdn", full_html=True)
    write_text(html, html_path)
    try:
        write_text(pio.to_json(fig, pretty=True), json_path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning(
            "JSON export failed",
            extra={"figure": stem, "error": str(exc)},
        )
    return FigureRecord(
        figure_id=stem,
        title=title,
        explainer_key=explainer_key,
        png_path=rel(png_path),
        html_path=rel(html_path),
        objective=objective,
        fig_json_path=rel(json_path),
        extra=dict(extra or {}),
    )


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def histogram_by_family(df: pd.DataFrame,
                        feature: str,
                        family_column: str = "family",
                        nbins: int = 60) -> go.Figure:
    """Overlaid histogram of ``feature``, one trace per family.

    Args:
        df: Input DataFrame.
        feature: Numeric column to plot.
        family_column: Column holding coarse family ids.
        nbins: Number of histogram bins.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If ``feature`` or ``family_column`` is missing.
    """
    if feature not in df.columns:
        raise FeatureError(f"feature {feature!r} not present")
    if family_column not in df.columns:
        raise FeatureError(f"family column {family_column!r} not present")
    fig = px.histogram(
        df,
        x=feature,
        color=family_column,
        nbins=int(nbins),
        histnorm="probability density",
        opacity=0.55,
        barmode="overlay",
        labels={feature: feature, family_column: "Family"},
    )
    fig.update_layout(
        xaxis_title=feature,
        yaxis_title="Density",
        legend_title_text="Family",
        bargap=0.02,
    )
    return fig


def kde_by_family(df: pd.DataFrame,
                  feature: str,
                  family_column: str = "family",
                  max_per_family: int = 20_000,
                  n_points: int = 200,
                  random_state: int = 1337) -> go.Figure:
    """Kernel-density overlay of ``feature`` per family.

    Uses a hand-rolled Gaussian KDE (Silverman bandwidth) so the function
    has no scipy dependency in the hot path and remains cheap on very
    large frames (rows are subsampled per family).

    Args:
        df: Input DataFrame.
        feature: Numeric column.
        family_column: Family column.
        max_per_family: Rows to sample per family before KDE.
        n_points: Grid points for the density curve.
        random_state: Seed for subsample.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing.
    """
    if feature not in df.columns or family_column not in df.columns:
        raise FeatureError(f"missing columns for KDE: {feature!r}, {family_column!r}")
    rng = np.random.default_rng(random_state)
    fig = go.Figure()
    valid = df[[feature, family_column]].dropna()
    if valid.empty:
        return fig
    grid = np.linspace(
        float(valid[feature].min()),
        float(valid[feature].max()),
        num=int(n_points),
    )
    for family, group in valid.groupby(family_column, sort=True):
        values = group[feature].to_numpy(dtype="float64", copy=False)
        if values.size > max_per_family:
            idx = rng.choice(values.size, size=max_per_family, replace=False)
            values = values[idx]
        if values.size < 2:
            continue
        std = float(np.std(values))
        if std <= 0.0:
            continue
        bandwidth = 1.06 * std * (values.size ** (-1.0 / 5.0))
        if bandwidth <= 0.0:
            continue
        diffs = (grid[:, None] - values[None, :]) / bandwidth
        kernel = np.exp(-0.5 * diffs ** 2) / np.sqrt(2.0 * np.pi)
        density = kernel.mean(axis=1) / bandwidth
        fig.add_trace(
            go.Scatter(
                x=grid,
                y=density,
                mode="lines",
                name=str(family),
                line={"width": 2},
            )
        )
    fig.update_layout(
        xaxis_title=feature,
        yaxis_title="Density (KDE)",
        legend_title_text="Family",
    )
    return fig


def boxplot_top_variance(df: pd.DataFrame,
                         features: Iterable[str],
                         family_column: str = "family",
                         top_n: int = 20) -> tuple[go.Figure, list[str]]:
    """Boxplots of the top-``top_n``-variance features, one panel per feature.

    Args:
        df: Input DataFrame.
        features: Candidate numeric features.
        family_column: Family column.
        top_n: Number of features to include (by variance).

    Returns:
        Tuple ``(figure, chosen_features)``. The figure is a Plotly
        ``make_subplots`` grid.

    Raises:
        FeatureError: If ``family_column`` is missing or no numeric feature
        survives.
    """
    if family_column not in df.columns:
        raise FeatureError(f"family column {family_column!r} not present")
    present = [f for f in features if f in df.columns and np.issubdtype(df[f].dtype, np.number)]
    if not present:
        raise FeatureError("no numeric features available for boxplots")
    chosen = _top_variance_features(df, present, int(top_n))
    plot_df = _sample_rows(df[[*chosen, family_column]])
    # Melt once to a long-form frame for make_subplots.
    long = plot_df.melt(
        id_vars=family_column,
        var_name="feature",
        value_name="value",
    )
    from plotly.subplots import make_subplots

    rows = int(np.ceil(len(chosen) / 4))
    fig = make_subplots(
        rows=rows,
        cols=4,
        subplot_titles=chosen,
        shared_yaxes=False,
        vertical_spacing=0.12,
        horizontal_spacing=0.06,
    )
    for i, feature in enumerate(chosen):
        row = i // 4 + 1
        col = i % 4 + 1
        subset = long[long["feature"] == feature]
        for family, group in subset.groupby(family_column, sort=True):
            fig.add_trace(
                go.Box(
                    y=group["value"],
                    name=str(family),
                    showlegend=(i == 0),
                    boxpoints=False,
                ),
                row=row,
                col=col,
            )
    fig.update_layout(
        title="Top-variance features — distribution per family",
        template="plotly_white",
        height=max(400, 220 * rows),
    )
    return fig, chosen


# --------------------------------------------------------------------------- #
# High-level runner
# --------------------------------------------------------------------------- #
def run_univariate(df: pd.DataFrame,
                   features: Sequence[str] | None = None,
                   max_features: int = 6,
                   family_column: str = "family",
                   out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the full univariate figure suite.

    Args:
        df: Input DataFrame post-cleaning.
        features: Optional feature subset. Defaults to the highest-variance
            numeric columns up to ``max_features``.
        max_features: Cap on features used for the histogram / KDE panels.
        family_column: Family column name.
        out_dir: Override the output directory.

    Returns:
        List of :class:`FigureRecord`, one per generated figure.

    Side effects:
        Writes PNG + HTML + JSON under ``artifacts/figures/`` (or ``out_dir``).

    Raises:
        FeatureError: If no numeric feature is available.
    """
    if features is None:
        numeric = [
            c for c in df.columns
            if c not in {"label", "family"} and np.issubdtype(df[c].dtype, np.number)
        ]
        if not numeric:
            raise FeatureError("no numeric features available for univariate EDA")
        features = _top_variance_features(df, numeric, max_features)

    records: list[FigureRecord] = []
    with Timer("eda.univariate") as t:
        plot_df = _sample_rows(df)
        for feature in features:
            if feature not in df.columns:
                continue
            hist_fig = histogram_by_family(plot_df, feature, family_column=family_column)
            records.append(
                _save_figure(
                    hist_fig,
                    figure_id=f"univariate_histogram_{feature}",
                    title=f"Distribution of {feature} by family",
                    objective="§4.3 Univariate distribution per family",
                    explainer_key=f"univariate.histogram.{feature}",
                    extra={"feature": feature, "rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
            kde_fig = kde_by_family(df, feature, family_column=family_column)
            records.append(
                _save_figure(
                    kde_fig,
                    figure_id=f"univariate_kde_{feature}",
                    title=f"Kernel density of {feature} by family",
                    objective="§4.3 Univariate KDE per family",
                    explainer_key=f"univariate.kde.{feature}",
                    extra={"feature": feature, "rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
        # Boxplot panel.
        numeric_all = [
            c for c in df.columns
            if c not in {"label", "family"} and np.issubdtype(df[c].dtype, np.number)
        ]
        if numeric_all:
            box_fig, chosen = boxplot_top_variance(df, numeric_all, family_column=family_column)
            records.append(
                _save_figure(
                    box_fig,
                    figure_id="univariate_boxplot_top_variance",
                    title="Top-20 variance features — boxplot per family",
                    objective="§4.3 Univariate boxplots (top-20 variance)",
                    explainer_key="univariate.boxplot.top_variance",
                    extra={"features": chosen, "rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
    _LOG.info(
        "univariate figures written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records