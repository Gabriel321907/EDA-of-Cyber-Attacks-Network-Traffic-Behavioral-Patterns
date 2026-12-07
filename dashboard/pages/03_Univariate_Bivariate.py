# FILE: dashboard/pages/03_Univariate_Bivariate.py
"""Univariate / Bivariate EDA page.

Renders the interactive univariate and bivariate figures produced by
``pipelines/03_eda.py`` and listed in ``artifacts/figures/gallery.json``.

The page is fully data-driven: it groups gallery entries by their
``explainer_key`` prefix and renders each figure with its "About this
chart" expander. Users can pick the family they want to focus on, and
each figure is filtered accordingly via
:mod:`dashboard.components.filters`.

If the gallery is missing, a neutral placeholder card points to
``pipelines/03_eda.py``.

Synopsis objective served: §4.13 page 03 (Univariate / Bivariate) +
user requirement "explain every chart, with a button if space is tight".

Side effects: reads ``artifacts/figures/gallery.json``; writes to
Streamlit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow as pa
import pyarrow.parquet as pq
import streamlit as st

from config.paths import PATHS
from dashboard.components.card import (
    page_header,
)
from dashboard.components.chart_studio import (
    CHART_GROUPS,
    build_chart_panels,
    load_chart_studio_data,
)
from dashboard.components.eda_gallery import render_gallery_figure
from dashboard.components.explainers import (
    get_explainer,
    render_explainer_expander,
)
from dashboard.theme.cyberpunk import BRAND, register_plotly_template
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.univariate")
_MAX_CHART_ROWS_PER_FAMILY = 5_000
_NON_FEATURE_COLUMNS = {"family", "label", "protocol"}


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _load_gallery() -> dict[str, Any]:
    """Return the parsed gallery payload.

    Returns:
        Parsed payload or ``{}``.
    """
    try:
        from src.eda.gallery import load_gallery

        return load_gallery()
    except Exception:  # noqa: BLE001
        _LOG.exception("gallery unavailable")
        return {}


def _group_figures(gallery: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Group gallery figures by their explainer prefix.

    Args:
        gallery: Parsed gallery payload.

    Returns:
        Mapping ``"univariate" | "bivariate"`` → list of figure dicts.
    """
    grouped: dict[str, list[dict[str, Any]]] = {"univariate": [], "bivariate": []}
    for entry in gallery.get("figures", []) or []:
        if not isinstance(entry, dict):
            continue
        key = str(entry.get("explainer_key", ""))
        if key.startswith("univariate."):
            grouped["univariate"].append(entry)
        elif key.startswith("bivariate."):
            grouped["bivariate"].append(entry)
    return grouped


@st.cache_data(ttl=3600, show_spinner=False)
def _load_numeric_features(path: str) -> list[str]:
    """Return numeric predictor columns without labels or categorical protocol."""
    schema = pq.ParquetFile(path).schema_arrow
    return [
        field.name
        for field in schema
        if field.name not in _NON_FEATURE_COLUMNS
        and (pa.types.is_integer(field.type) or pa.types.is_floating(field.type))
    ]


def _summarize_values(values: Any) -> dict[str, Any]:
    """Calculate distribution shape and robust outlier statistics."""
    series = pd.to_numeric(pd.Series(values), errors="coerce")
    series = series.replace([np.inf, -np.inf], np.nan).dropna()
    count = int(series.size)
    if not count:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "p01": None,
            "p99": None,
            "skewness": None,
            "excess_kurtosis": None,
            "outlier_count": 0,
            "outlier_pct": None,
            "shape": "No data",
        }

    q1, q3 = (float(value) for value in series.quantile([0.25, 0.75]))
    iqr = q3 - q1
    outliers = (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)
    p01, p99 = (float(value) for value in series.quantile([0.01, 0.99]))
    skewness = float(series.skew())
    if not np.isfinite(skewness):
        skewness = None
    kurtosis = float(series.kurt())
    if not np.isfinite(kurtosis):
        kurtosis = None

    if count < 20:
        shape = "Small sample"
    elif skewness is None:
        shape = "No variation"
    elif skewness > 0.5:
        shape = "Right-skewed"
    elif skewness < -0.5:
        shape = "Left-skewed"
    else:
        shape = "Approximately symmetric"

    return {
        "count": count,
        "mean": float(series.mean()),
        "median": float(series.median()),
        "minimum": float(series.min()),
        "p01": p01,
        "p99": p99,
        "skewness": skewness,
        "excess_kurtosis": kurtosis,
        "outlier_count": int(outliers.sum()),
        "outlier_pct": float(outliers.mean() * 100.0),
        "shape": shape,
    }


@st.cache_data(ttl=1800, max_entries=8, show_spinner=False)
def _load_distribution_data(path: str,
                            feature: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load per-family statistics and a bounded chart sample for one feature."""
    frame = pd.read_parquet(path, columns=[feature, "family"])
    frame[feature] = pd.to_numeric(frame[feature], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[feature, "family"]
    )

    summaries: list[dict[str, Any]] = []
    chart_rows: list[dict[str, Any]] = []
    for family, group in frame.groupby("family", sort=True):
        family_name = str(family)
        summary = _summarize_values(group[feature])
        summary["family"] = family_name
        summaries.append(summary)

        values = group[feature]
        sample = values.sample(
            n=min(len(values), _MAX_CHART_ROWS_PER_FAMILY),
            random_state=1337,
        ).to_numpy()
        if len(values) > _MAX_CHART_ROWS_PER_FAMILY:
            sample = np.concatenate((sample, [values.min(), values.max()]))
        chart_rows.extend(
            {"family": family_name, "value": float(value)}
            for value in sample
        )
    return summaries, chart_rows


def _format_number(value: float | None) -> str:
    """Format a statistic compactly for dashboard cards."""
    return "n/a" if value is None else f"{value:,.4g}"


def _render_distribution_explorer(path: Path, features: list[str]) -> None:
    """Render the interactive feature-distribution and skewness analysis."""
    st.caption(
        f"Explore {len(features)} numeric features. Summary statistics use the "
        "complete validation split; chart samples are capped for responsiveness. "
        "Values are model-ready and may be standardized or engineered."
    )
    feature_controls = st.columns([1.5, 1])
    default_feature = (
        features.index("fwd_pkt_len_min") if "fwd_pkt_len_min" in features else 0
    )
    with feature_controls[0]:
        feature = st.selectbox(
            "Numeric feature",
            options=features,
            index=default_feature,
            key="eda-distribution-feature-v2",
        )

    try:
        with st.spinner("Calculating distribution statistics…"):
            summaries, chart_rows = _load_distribution_data(str(path), feature)
    except (OSError, ValueError, pa.ArrowException):
        _LOG.exception(
            "failed loading feature distribution",
            extra={"feature": feature, "path": str(path)},
        )
        st.error("The selected feature could not be read. Check the dashboard log for details.")
        return

    if not summaries or not chart_rows:
        st.warning("No finite values are available for this feature.")
        return

    families = [str(summary["family"]) for summary in summaries]
    family_index = families.index("benign") if "benign" in families else 0
    with feature_controls[1]:
        family = st.selectbox(
            "Traffic family",
            options=families,
            index=family_index,
            key="eda-distribution-family",
        )

    chart_controls = st.columns([1, 1, 1.2])
    with chart_controls[0]:
        bins = st.slider(
            "Histogram bins",
            min_value=20,
            max_value=100,
            value=60,
            step=10,
            key="eda-distribution-bins",
        )
    with chart_controls[1]:
        density = st.selectbox(
            "Vertical scale",
            options=["Density", "Count"],
            key="eda-distribution-scale",
        )
    with chart_controls[2]:
        range_view = st.selectbox(
            "Chart range",
            options=["Central 98%", "Full range"],
            help="The central view trims the 1st–99th percentiles for readability; cards always use all rows.",
            key="eda-distribution-range",
        )

    summary_by_family = {item["family"]: item for item in summaries}
    selected_summary = summary_by_family[family]
    can_log_view = all(
        item["minimum"] is not None and item["minimum"] >= 0
        for item in summaries
    )
    log_view = st.checkbox(
        "Use log1p view to reveal long tails",
        value=False,
        disabled=not can_log_view,
        help="Charts use log1p(value); the summary cards always use the original values.",
        key=f"eda-distribution-log-view-{feature}",
    )

    metric_columns = st.columns(4)
    skewness = selected_summary["skewness"]
    with metric_columns[0]:
        st.metric(
            "Skewness",
            _format_number(skewness),
            delta=selected_summary["shape"],
            delta_color="off",
            help="Above +0.5 is right-skewed; below -0.5 is left-skewed.",
        )
    with metric_columns[1]:
        st.metric(
            "Mean / median",
            f"{_format_number(selected_summary['mean'])} / "
            f"{_format_number(selected_summary['median'])}",
            help="A mean above the median commonly accompanies a long right tail.",
        )
    with metric_columns[2]:
        kurtosis = selected_summary["excess_kurtosis"]
        tail_label = (
            "Heavy tails" if kurtosis is not None and kurtosis > 1
            else "Light tails" if kurtosis is not None and kurtosis < -1
            else "Moderate tails" if kurtosis is not None
            else "Unavailable"
        )
        st.metric(
            "Excess kurtosis",
            _format_number(kurtosis),
            delta=tail_label,
            delta_color="off",
            help="Near zero is normal-like; positive values indicate heavier tails.",
        )
    with metric_columns[3]:
        outlier_pct = selected_summary["outlier_pct"]
        st.metric(
            "Beyond 1.5 × IQR",
            "n/a" if outlier_pct is None else f"{outlier_pct:.1f}%",
            delta=f"{selected_summary['outlier_count']:,} rows",
            delta_color="off",
            help="Tukey fences flag extreme values for review; they do not prove an error.",
        )

    st.caption(
        f"Cards and skewness use all {selected_summary['count']:,} validation rows "
        f"for {family}; distribution charts use up to "
        f"{_MAX_CHART_ROWS_PER_FAMILY:,} sampled rows per family. "
        + (
            "The histogram and violin show each family's 1st–99th percentile range."
            if range_view == "Central 98%"
            else "The distribution charts include each family's complete sampled range."
        )
    )

    chart_frame = pd.DataFrame(chart_rows)
    if range_view == "Central 98%":
        bounds = {
            item["family"]: (item["p01"], item["p99"])
            for item in summaries
        }
        lower = chart_frame["family"].map(
            {name: values[0] for name, values in bounds.items()}
        )
        upper = chart_frame["family"].map(
            {name: values[1] for name, values in bounds.items()}
        )
        chart_frame = chart_frame[
            (chart_frame["value"] >= lower) & (chart_frame["value"] <= upper)
        ]
    chart_frame["display_value"] = (
        np.log1p(chart_frame["value"]) if log_view else chart_frame["value"]
    )
    selected_frame = chart_frame[chart_frame["family"] == family]
    selected_values = selected_frame["display_value"].to_numpy()
    axis_title = f"log1p({feature})" if log_view else feature
    template = register_plotly_template()

    histogram = go.Figure(
        go.Histogram(
            x=selected_values,
            nbinsx=bins,
            histnorm="probability density" if density == "Density" else None,
            marker={"color": BRAND.family_color(family), "opacity": 0.78},
            name=family,
            hovertemplate=(
                f"Range: %{{x}}<br>{'Density' if density == 'Density' else 'Rows'}: "
                "%{y}<extra></extra>"
            ),
        )
    )
    center_x = (
        float(np.log1p(selected_summary["mean"]))
        if log_view
        else selected_summary["mean"]
    )
    median_x = (
        float(np.log1p(selected_summary["median"]))
        if log_view
        else selected_summary["median"]
    )
    view_min = float(np.min(selected_values))
    view_max = float(np.max(selected_values))
    for x_value, label, color in (
        (center_x, "Mean", BRAND.color("primary")),
        (median_x, "Median", BRAND.color("accent_5")),
    ):
        if view_min <= x_value <= view_max:
            histogram.add_vline(
                x=x_value,
                line_dash="dash",
                line_color=color,
                annotation_text=label,
                annotation_position="top",
            )
    histogram.update_layout(
        template=template,
        title=f"{feature} distribution · {family}",
        xaxis_title=axis_title,
        yaxis_title="Probability density" if density == "Density" else "Rows",
        showlegend=False,
        height=420,
        margin={"t": 55, "b": 45, "l": 50, "r": 20},
    )

    skew_rows = [
        item for item in summaries
        if item["skewness"] is not None
    ]
    skew_chart = go.Figure(
        go.Bar(
            x=[item["skewness"] for item in skew_rows],
            y=[item["family"] for item in skew_rows],
            orientation="h",
            marker_color=[
                BRAND.family_color(item["family"]) for item in skew_rows
            ],
            text=[f"{item['skewness']:+.2f}" for item in skew_rows],
            textposition="outside",
            hovertemplate="%{y}<br>Skewness: %{x:.3f}<extra></extra>",
        )
    )
    skew_chart.add_vline(x=0, line_color=BRAND.color("border"), line_width=1)
    skew_chart.update_layout(
        template=template,
        title="Skewness by family",
        xaxis_title="Skewness (processed feature values)",
        yaxis_title="",
        height=420,
        margin={"t": 55, "b": 45, "l": 100, "r": 35},
    )

    histogram_column, skew_column = st.columns([1.2, 0.8])
    with histogram_column:
        st.plotly_chart(
            histogram,
            use_container_width=True,
            theme=None,
            key="eda-selected-family-histogram",
        )
        explainer = get_explainer(f"univariate.histogram.{feature}")
        if explainer is not None:
            render_explainer_expander(explainer)
    with skew_column:
        st.plotly_chart(
            skew_chart,
            use_container_width=True,
            theme=None,
            key="eda-family-skewness",
        )
        explainer = get_explainer("univariate.skewness_by_family")
        if explainer is not None:
            render_explainer_expander(explainer)

    comparison = px.violin(
        chart_frame,
        x="family",
        y="display_value",
        color="family",
        color_discrete_map=BRAND.family_colors,
        box=True,
        points=False,
        labels={"family": "Traffic family", "display_value": axis_title},
    )
    comparison.update_layout(
        template=template,
        title=f"Distribution shape across families · {feature}",
        showlegend=False,
        height=440,
    )
    st.plotly_chart(
        comparison,
        use_container_width=True,
        theme=None,
        key="eda-family-violin",
    )
    explainer = get_explainer(f"bivariate.violin.{feature}")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Rendering a single figure
# --------------------------------------------------------------------------- #
def _render_figure(entry: dict[str, Any], key_prefix: str) -> None:
    """Render one persisted gallery figure with its chart explanation."""
    render_gallery_figure(entry, key_prefix=key_prefix)


# --------------------------------------------------------------------------- #
# Render section
# --------------------------------------------------------------------------- #
def _render_group(title: str, entries: list[dict[str, Any]]) -> None:
    """Render one group of figures.

    Args:
        title: Group title (``"Univariate"`` / ``"Bivariate"``).
        entries: Gallery entries.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:20px 0 8px 0;font-size:16px;font-weight:600;"
        f"letter-spacing:0.01em;'>{title}</h3>",
        unsafe_allow_html=True,
    )
    if not entries:
        st.info(
            "No figures in this group yet — run `pipelines/03_eda.py` to "
            "generate the gallery."
        )
        return
    chart_index = st.selectbox(
        "Choose a chart",
        options=range(len(entries)),
        format_func=lambda index: str(
            entries[index].get("title")
            or entries[index].get("figure_id")
            or entries[index].get("id")
            or f"Chart {index + 1}"
        ),
        key=f"eda-gallery-select-{title.lower().replace(' ', '-')}",
    )
    _render_figure(entries[chart_index], key_prefix=title.lower().replace(" ", "-"))


def _render_complete_gallery(gallery: dict[str, Any]) -> None:
    """Show up to four selected figures from any generated EDA stage."""
    category_prefixes = {
        "Univariate distributions": ("univariate.",),
        "Bivariate relationships": ("bivariate.",),
        "Correlation structure": ("multivariate.",),
        "Attack signatures": ("signatures.",),
        "Source-to-verdict flow": ("sankey.",),
        "Traffic over time": ("temporal.",),
    }
    all_entries = [
        entry for entry in gallery.get("figures", []) or []
        if isinstance(entry, dict)
    ]
    category_entries = {
        label: [
            entry for entry in all_entries
            if str(entry.get("explainer_key", "")).startswith(prefixes)
        ]
        for label, prefixes in category_prefixes.items()
    }
    categories = [label for label, entries in category_entries.items() if entries]
    if not categories:
        st.info("The generated EDA chart gallery is not available.")
        return

    st.caption(
        f"{len(all_entries)} saved interactive charts across "
        f"{len(categories)} analysis areas. Select up to four charts to compare."
    )
    category = st.selectbox(
        "Analysis area",
        options=categories,
        format_func=lambda label: (
            f"{label} · {len(category_entries[label])} charts"
        ),
        key="eda-library-category",
    )
    entries = category_entries[category]
    by_id = {
        str(entry.get("figure_id") or entry.get("id") or f"chart-{index}"): entry
        for index, entry in enumerate(entries)
    }
    figure_ids = list(by_id)
    selected_ids = st.multiselect(
        "Choose charts",
        options=figure_ids,
        default=figure_ids[:min(4, len(figure_ids))],
        format_func=lambda figure_id: str(
            by_id[figure_id].get("title", figure_id)
        ),
        max_selections=4,
        key=f"eda-library-figures-{category.lower().replace(' ', '-')}",
    )
    for row_start in range(0, len(selected_ids), 2):
        columns = st.columns(2)
        for column_index, figure_id in enumerate(selected_ids[row_start:row_start + 2]):
            with columns[column_index]:
                _render_figure(
                    by_id[figure_id],
                    key_prefix=f"full-gallery-{category.lower().replace(' ', '-')}",
                )


def _render_chart_type_studio(path: Path, features: list[str]) -> None:
    """Render a broad interactive chart showcase from validation data."""
    st.caption(
        "Explore 16 chart types built from validation traffic. Distribution "
        "comparisons use a balanced sample so rare families remain visible; "
        "family pie, donut, and count charts use the complete validation split."
    )
    feature_controls = st.columns(4)
    preferred = {
        "feature": "fwd_pkt_len_min",
        "x": "src_port",
        "y": "fwd_pkt_len_mean",
        "z": "fwd_pkt_len_std",
    }

    def preferred_index(name: str, options: list[str]) -> int:
        value = preferred[name]
        return options.index(value) if value in options else 0

    with feature_controls[0]:
        feature = st.selectbox(
            "Distribution feature",
            options=features,
            index=preferred_index("feature", features),
            key="eda-studio-feature",
        )
    with feature_controls[1]:
        x_feature = st.selectbox(
            "X-axis feature",
            options=features,
            index=preferred_index("x", features),
            key="eda-studio-x-feature",
        )
    y_options = [column for column in features if column != x_feature]
    with feature_controls[2]:
        y_feature = st.selectbox(
            "Y-axis feature",
            options=y_options,
            index=preferred_index("y", y_options),
            key="eda-studio-y-feature",
        )
    z_options = [
        column for column in features
        if column not in {x_feature, y_feature}
    ]
    with feature_controls[3]:
        z_feature = st.selectbox(
            "3D Z-axis feature",
            options=z_options,
            index=preferred_index("z", z_options),
            key="eda-studio-z-feature",
        )

    default_matrix_features = features[:min(8, len(features))]
    matrix_features = st.multiselect(
        "Features for correlation heatmap and scatter matrix",
        options=features,
        default=default_matrix_features,
        max_selections=10,
        help="Choose up to 10 numeric features; the scatter matrix shows the first four.",
        key="eda-studio-matrix-features",
    )
    if len(matrix_features) < 3:
        st.info(
            "The correlation and scatter-matrix views need at least three "
            "features; the selected X, Y, and Z features will fill the gaps."
        )

    if st.button(
        "Generate all 16 chart types",
        type="primary",
        key="eda-studio-generate",
    ):
        st.session_state["eda-studio-generated"] = True
    if not st.session_state.get("eda-studio-generated", False):
        st.info(
            "Choose features above, then generate the charts. This keeps the "
            "other EDA views quick to open."
        )
        return

    columns = tuple(dict.fromkeys(
        [feature, x_feature, y_feature, z_feature, *matrix_features]
    ))
    try:
        with st.spinner("Preparing chart samples from validation data…"):
            balanced_sample, population_sample, family_counts = load_chart_studio_data(
                str(path),
                columns,
            )
    except (OSError, ValueError, KeyError, pa.ArrowException):
        _LOG.exception(
            "failed preparing chart studio data",
            extra={"features": columns, "path": str(path)},
        )
        st.error("Chart data could not be prepared. Check the dashboard log for details.")
        return

    if balanced_sample.empty or family_counts.empty:
        st.warning("No complete validation rows are available for the selected features.")
        return

    panels = build_chart_panels(
        balanced_sample,
        population_sample,
        family_counts,
        feature,
        x_feature,
        y_feature,
        z_feature,
        matrix_features,
    )
    panel_by_key = {panel.key: panel for panel in panels}
    for group_title, chart_keys in CHART_GROUPS:
        st.markdown(f"#### {group_title}")
        group_panels = [
            panel_by_key[key] for key in chart_keys if key in panel_by_key
        ]
        for row_start in range(0, len(group_panels), 2):
            columns_layout = st.columns(2)
            for column_index, panel in enumerate(
                group_panels[row_start:row_start + 2]
            ):
                with columns_layout[column_index]:
                    st.plotly_chart(
                        panel.figure,
                        use_container_width=True,
                        theme=None,
                        key=f"eda-studio-chart-{panel.key}",
                    )
                    with st.expander(f"About this chart — {panel.title}"):
                        st.caption(panel.explanation)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Univariate / Bivariate page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "EDA: distributions and relationships",
        "EXPLORATORY DATA ANALYSIS",
        "Explore feature shapes, skew, tails, outliers, and relationships by family.",
    )
    gallery = _load_gallery()
    validation_path = PATHS.data_processed / "val.parquet"
    if not validation_path.exists():
        st.error(f"Validation data is missing: {validation_path}")
        return

    try:
        features = _load_numeric_features(str(validation_path))
    except (OSError, ValueError, pa.ArrowException):
        _LOG.exception(
            "failed reading validation schema",
            extra={"path": str(validation_path)},
        )
        st.error("Feature columns could not be read. Check the dashboard log for details.")
        return
    if not features:
        st.error("No numeric feature columns were found in the validation data.")
        return

    grouped = _group_figures(gallery)
    tabs = st.tabs(
        [
            "Distribution explorer",
            "Density & range",
            "Relationships",
            "Chart type studio",
            "Full chart gallery",
        ]
    )
    with tabs[0]:
        _render_distribution_explorer(validation_path, features)
    with tabs[1]:
        density_entries = [
            entry for entry in grouped["univariate"]
            if str(entry.get("explainer_key", "")).startswith("univariate.kde.")
        ]
        boxplot_entries = [
            entry for entry in grouped["univariate"]
            if str(entry.get("explainer_key", "")).startswith("univariate.boxplot.")
        ]
        _render_group("Density curves", density_entries)
        _render_group("Feature boxplots", boxplot_entries)
    with tabs[2]:
        _render_group("Bivariate relationships", grouped["bivariate"])
    with tabs[3]:
        _render_chart_type_studio(validation_path, features)
    with tabs[4]:
        _render_complete_gallery(gallery)


__all__ = ["render"]