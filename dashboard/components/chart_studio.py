"""Reusable chart builders for the interactive EDA chart-type studio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.theme.cyberpunk import BRAND, register_plotly_template

_ROWS_PER_FAMILY = 600
_GLOBAL_SAMPLE_ROWS = 10_000
_MAX_MATRIX_ROWS = 1_500
_MAX_3D_ROWS = 2_000


@dataclass(frozen=True)
class ChartPanel:
    """A chart and its short on-page interpretation."""

    key: str
    title: str
    figure: go.Figure
    explanation: str


CHART_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Distributions",
        ("histogram", "density", "box", "violin", "ecdf", "area"),
    ),
    (
        "Class composition",
        ("family_bar", "feature_bins", "pie", "donut"),
    ),
    (
        "Relationships",
        ("scatter", "bubble", "trend", "correlation", "scatter_matrix", "scatter_3d"),
    ),
)


@st.cache_data(ttl=1800, max_entries=4, show_spinner=False)
def load_chart_studio_data(
    path: str,
    columns: tuple[str, ...],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return class-balanced and population samples plus full class counts."""
    feature_columns = tuple(dict.fromkeys(column for column in columns if column != "family"))
    if not feature_columns:
        raise ValueError("At least one numeric feature is required.")

    source = pd.read_parquet(path, columns=[*feature_columns, "family"])
    source["family"] = source["family"].astype("string")
    family_counts = (
        source.groupby("family", dropna=True)
        .size()
        .rename("count")
        .reset_index()
    )
    clean = source.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["family", *feature_columns]
    )
    if clean.empty:
        empty = clean.reset_index(drop=True)
        return empty, empty, family_counts

    balanced = pd.concat(
        [
            group.sample(
                n=min(len(group), _ROWS_PER_FAMILY),
                random_state=1337,
            )
            for _, group in clean.groupby("family", sort=True)
        ],
        ignore_index=True,
    )
    population = clean.sample(
        n=min(len(clean), _GLOBAL_SAMPLE_ROWS),
        random_state=2026,
    ).reset_index(drop=True)
    return balanced.reset_index(drop=True), population, family_counts


def _styled(figure: go.Figure, title: str, height: int = 390) -> go.Figure:
    figure.update_layout(
        template=register_plotly_template(),
        title=title,
        height=height,
        margin={"t": 58, "b": 45, "l": 55, "r": 30},
    )
    return figure


def _panel(key: str, title: str, figure: go.Figure, explanation: str) -> ChartPanel:
    return ChartPanel(key=key, title=title, figure=figure, explanation=explanation)


def _smoothed_density(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Estimate a smooth density by applying a Gaussian kernel to histogram bins."""
    finite_values = values[np.isfinite(values)]
    if len(finite_values) < 2 or np.ptp(finite_values) == 0:
        return np.array([]), np.array([])

    lower, upper = np.quantile(finite_values, [0.005, 0.995])
    if lower == upper:
        lower, upper = float(finite_values.min()), float(finite_values.max())
    counts, edges = np.histogram(
        finite_values,
        bins=80,
        range=(lower, upper),
        density=True,
    )
    offsets = np.arange(-6, 7, dtype=float)
    kernel = np.exp(-0.5 * (offsets / 1.6) ** 2)
    kernel /= kernel.sum()
    density = np.convolve(counts, kernel, mode="same")
    return (edges[:-1] + edges[1:]) / 2, density


def _sample_rows(frame: pd.DataFrame, maximum: int, seed: int) -> pd.DataFrame:
    if len(frame) <= maximum:
        return frame
    return frame.sample(n=maximum, random_state=seed)


def build_chart_panels(
    balanced_sample: pd.DataFrame,
    population_sample: pd.DataFrame,
    family_counts: pd.DataFrame,
    feature: str,
    x_feature: str,
    y_feature: str,
    z_feature: str,
    correlation_features: Iterable[str],
) -> list[ChartPanel]:
    """Build 16 complementary Plotly chart types from validation data."""
    template = register_plotly_template()
    palette = dict(BRAND.family_colors)
    available = [
        column
        for column in dict.fromkeys(correlation_features)
        if column in population_sample.columns
    ]
    for column in (x_feature, y_feature, z_feature):
        if column in population_sample.columns and column not in available:
            available.append(column)
    matrix_features = available[:10]

    distribution_data = balanced_sample.dropna(subset=[feature, "family"])
    relationship_data = balanced_sample.dropna(
        subset=[x_feature, y_feature, z_feature, "family"]
    )
    population_relationships = population_sample.dropna(
        subset=[x_feature, y_feature, z_feature, "family"]
    )
    family_colors = {
        str(family): BRAND.family_color(str(family))
        for family in balanced_sample["family"].dropna().unique()
    }
    count_data = family_counts.sort_values("count", ascending=False).copy()
    count_data["family"] = count_data["family"].astype(str)
    count_colors = {
        str(family): BRAND.family_color(str(family))
        for family in count_data["family"]
    }
    panels: list[ChartPanel] = []

    histogram = px.histogram(
        distribution_data,
        x=feature,
        color="family",
        color_discrete_map=family_colors,
        nbins=50,
        histnorm="probability density",
        barmode="overlay",
        opacity=0.55,
        title=f"Histogram · {feature} by family",
        labels={feature: feature, "family": "Traffic family"},
    )
    histogram.update_layout(template=template, height=390)
    panels.append(
        _panel(
            "histogram",
            "Histogram",
            histogram,
            "Overlaid density histograms compare feature shape across an equal-sized sample from each family.",
        )
    )

    density_figure = go.Figure()
    for family, group in distribution_data.groupby("family", sort=True):
        x_values, y_values = _smoothed_density(group[feature].to_numpy(dtype=float))
        if len(x_values):
            density_figure.add_trace(
                go.Scatter(
                    x=x_values,
                    y=y_values,
                    mode="lines",
                    name=str(family),
                    line={"color": BRAND.family_color(str(family)), "width": 2},
                )
            )
    _styled(density_figure, f"Smoothed density curve · {feature}")
    density_figure.update_layout(xaxis_title=feature, yaxis_title="Density")
    panels.append(
        _panel(
            "density",
            "Density curve",
            density_figure,
            "Smoothed curves make multiple peaks and long tails easier to compare than bars alone.",
        )
    )

    box = px.box(
        distribution_data,
        x="family",
        y=feature,
        color="family",
        color_discrete_map=family_colors,
        points="outliers",
        title=f"Box plot · {feature} by family",
        labels={"family": "Traffic family", feature: feature},
    )
    box.update_layout(template=template, height=390, showlegend=False)
    panels.append(
        _panel(
            "box",
            "Box plot",
            box,
            "The box shows the interquartile range and median; points beyond the whiskers are potential outliers.",
        )
    )

    violin = px.violin(
        distribution_data,
        x="family",
        y=feature,
        color="family",
        color_discrete_map=family_colors,
        box=True,
        points=False,
        title=f"Violin plot · {feature} by family",
        labels={"family": "Traffic family", feature: feature},
    )
    violin.update_layout(template=template, height=390, showlegend=False)
    panels.append(
        _panel(
            "violin",
            "Violin plot",
            violin,
            "The violin width indicates where observations are concentrated; the embedded box marks quartiles.",
        )
    )

    ecdf = px.ecdf(
        distribution_data,
        x=feature,
        color="family",
        color_discrete_map=family_colors,
        title=f"Empirical cumulative distribution · {feature}",
        labels={feature: feature, "ecdf": "Cumulative proportion"},
    )
    ecdf.update_layout(template=template, height=390, yaxis_title="Cumulative proportion")
    panels.append(
        _panel(
            "ecdf",
            "Cumulative distribution",
            ecdf,
            "At any x value, the curve gives the proportion of that family at or below it.",
        )
    )

    area_figure = go.Figure()
    feature_values = distribution_data[feature].to_numpy(dtype=float)
    lower, upper = np.quantile(feature_values, [0.01, 0.99])
    if lower == upper:
        lower, upper = float(feature_values.min()), float(feature_values.max())
    if lower == upper:
        edges = np.linspace(lower - 0.5, upper + 0.5, 31)
    else:
        edges = np.linspace(lower, upper, 31)
    for family, group in distribution_data.groupby("family", sort=True):
        values = group[feature].to_numpy(dtype=float)
        counts, _ = np.histogram(values, bins=edges)
        area_figure.add_trace(
            go.Scatter(
                x=(edges[:-1] + edges[1:]) / 2,
                y=counts,
                mode="lines",
                name=str(family),
                stackgroup="one",
                line={"color": BRAND.family_color(str(family))},
            )
        )
    _styled(area_figure, f"Stacked area · {feature} ranges")
    area_figure.update_layout(xaxis_title=feature, yaxis_title="Sample rows per bin")
    panels.append(
        _panel(
            "area",
            "Stacked area",
            area_figure,
            "Stacked bands show where the balanced family sample accumulates across feature ranges.",
        )
    )

    family_bar = px.bar(
        count_data,
        x="family",
        y="count",
        color="family",
        color_discrete_map=count_colors,
        text="count",
        title="Validation rows by family",
        labels={"family": "Traffic family", "count": "Validation rows"},
    )
    family_bar.update_traces(texttemplate="%{text:,}", textposition="outside")
    family_bar.update_layout(template=template, height=390, showlegend=False)
    panels.append(
        _panel(
            "family_bar",
            "Family-count bar chart",
            family_bar,
            "Unlike the comparison plots, these bars use the complete validation split and show class imbalance.",
        )
    )

    bin_edges = np.linspace(lower, upper, 11) if lower != upper else np.linspace(lower - 0.5, upper + 0.5, 11)
    binned = distribution_data.copy()
    binned["feature range"] = pd.cut(
        binned[feature],
        bins=bin_edges,
        include_lowest=True,
        duplicates="drop",
    ).astype(str)
    bin_counts = (
        binned.groupby(["feature range", "family"], observed=True)
        .size()
        .rename("sample rows")
        .reset_index()
    )
    feature_bins = px.bar(
        bin_counts,
        x="feature range",
        y="sample rows",
        color="family",
        color_discrete_map=family_colors,
        barmode="group",
        title=f"Grouped bar chart · {feature} ranges by family",
        labels={"feature range": "Feature range", "family": "Traffic family"},
    )
    feature_bins.update_layout(template=template, height=390)
    panels.append(
        _panel(
            "feature_bins",
            "Grouped bar chart",
            feature_bins,
            "Grouped bars compare how often each family falls into the same feature-value ranges.",
        )
    )

    pie = go.Figure(
        go.Pie(
            labels=count_data["family"],
            values=count_data["count"],
            hole=0,
            marker={"colors": [count_colors[name] for name in count_data["family"]]},
            textinfo="label+percent",
            hovertemplate="%{label}<br>%{value:,} rows (%{percent})<extra></extra>",
        )
    )
    _styled(pie, "Pie chart · validation family share")
    panels.append(
        _panel(
            "pie",
            "Pie chart",
            pie,
            "Each slice shows a family's share of all validation rows.",
        )
    )

    donut = go.Figure(
        go.Pie(
            labels=count_data["family"],
            values=count_data["count"],
            hole=0.58,
            marker={"colors": [count_colors[name] for name in count_data["family"]]},
            textinfo="percent",
            hovertemplate="%{label}<br>%{value:,} rows (%{percent})<extra></extra>",
        )
    )
    _styled(donut, "Donut chart · validation family share")
    panels.append(
        _panel(
            "donut",
            "Donut chart",
            donut,
            "The center-hole version emphasizes proportions while retaining exact counts on hover.",
        )
    )

    scatter_data = _sample_rows(population_relationships, _MAX_3D_ROWS * 2, 71)
    scatter = px.scatter(
        scatter_data,
        x=x_feature,
        y=y_feature,
        color="family",
        color_discrete_map=family_colors,
        opacity=0.62,
        render_mode="webgl",
        title=f"Scatter plot · {x_feature} vs {y_feature}",
        labels={"family": "Traffic family"},
    )
    scatter.update_layout(template=template, height=390)
    panels.append(
        _panel(
            "scatter",
            "Scatter plot",
            scatter,
            "Each point is a sampled flow; color reveals whether families occupy different feature regions.",
        )
    )

    means = (
        relationship_data.groupby("family", sort=True)
        .agg(**{x_feature: (x_feature, "mean"), y_feature: (y_feature, "mean")})
        .reset_index()
        .merge(count_data, on="family", how="left")
    )
    bubble = px.scatter(
        means,
        x=x_feature,
        y=y_feature,
        size="count",
        color="family",
        color_discrete_map=count_colors,
        size_max=55,
        hover_name="family",
        hover_data={"count": ":,", x_feature: ":.4g", y_feature: ":.4g"},
        title=f"Bubble chart · family means of {x_feature} and {y_feature}",
        labels={"count": "Validation rows"},
    )
    bubble.update_layout(template=template, height=390)
    panels.append(
        _panel(
            "bubble",
            "Bubble chart",
            bubble,
            "Each bubble is one family; position is its sampled feature mean and size reflects its full row count.",
        )
    )

    trend_rows: list[dict[str, object]] = []
    for family, group in relationship_data.groupby("family", sort=True):
        if group[x_feature].nunique(dropna=True) < 2:
            continue
        x_bins = pd.qcut(group[x_feature], q=10, duplicates="drop")
        trend = (
            group.assign(_x_bin=x_bins)
            .groupby("_x_bin", observed=True)
            .agg(x_value=(x_feature, "median"), y_value=(y_feature, "mean"))
            .dropna()
            .sort_values("x_value")
        )
        trend_rows.extend(
            {"family": str(family), "x_value": row.x_value, "y_value": row.y_value}
            for row in trend.itertuples()
        )
    if trend_rows:
        trend_figure = px.line(
            pd.DataFrame(trend_rows),
            x="x_value",
            y="y_value",
            color="family",
            color_discrete_map=family_colors,
            markers=True,
            title=f"Binned trend line · {y_feature} by {x_feature}",
            labels={"x_value": x_feature, "y_value": f"Mean {y_feature}"},
        )
        trend_figure.update_layout(template=template, height=390)
    else:
        trend_figure = go.Figure()
        trend_figure.add_annotation(
            text="A trend line needs at least two distinct X values per family.",
            x=0.5,
            y=0.5,
            xref="paper",
            yref="paper",
            showarrow=False,
        )
        _styled(trend_figure, f"Binned trend line · {y_feature} by {x_feature}")
    panels.append(
        _panel(
            "trend",
            "Trend line",
            trend_figure,
            "Points show average y values within x-feature quantile bins, reducing scatter noise.",
        )
    )

    correlation_data = population_sample[matrix_features].corr(method="spearman")
    correlation = go.Figure(
        go.Heatmap(
            z=correlation_data.to_numpy(),
            x=correlation_data.columns,
            y=correlation_data.index,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale="RdBu",
            colorbar={"title": "Spearman ρ"},
            hovertemplate="%{y} × %{x}<br>ρ = %{z:.3f}<extra></extra>",
        )
    )
    _styled(correlation, "Correlation heatmap · Spearman feature map", height=470)
    panels.append(
        _panel(
            "correlation",
            "Correlation heatmap",
            correlation,
            "Spearman correlation highlights monotonic feature relationships; it is calculated on a population sample.",
        )
    )

    matrix_data = _sample_rows(
        balanced_sample.dropna(subset=matrix_features + ["family"]),
        _MAX_MATRIX_ROWS,
        97,
    )
    scatter_matrix = px.scatter_matrix(
        matrix_data,
        dimensions=matrix_features[:4],
        color="family",
        color_discrete_map=family_colors,
        opacity=0.5,
        title="Scatter-matrix · selected features",
    )
    scatter_matrix.update_layout(template=template, height=650)
    panels.append(
        _panel(
            "scatter_matrix",
            "Scatter matrix",
            scatter_matrix,
            "The matrix displays pairwise scatter plots for the first four selected features.",
        )
    )

    three_d_data = _sample_rows(population_relationships, _MAX_3D_ROWS, 103)
    scatter_3d = px.scatter_3d(
        three_d_data,
        x=x_feature,
        y=y_feature,
        z=z_feature,
        color="family",
        color_discrete_map=family_colors,
        opacity=0.68,
        title=f"3D scatter · {x_feature}, {y_feature}, {z_feature}",
    )
    scatter_3d.update_layout(template=template, height=470)
    panels.append(
        _panel(
            "scatter_3d",
            "3D scatter plot",
            scatter_3d,
            "Rotate the plot to inspect class separation across three numeric features.",
        )
    )

    return panels
