"""Shared rendering for persisted EDA gallery figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from config.paths import PATHS
from dashboard.components.explainers import get_explainer, render_explainer_expander
from dashboard.theme.cyberpunk import BRAND, register_plotly_template
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.components.eda_gallery")


def load_plotly_figure(path: Path) -> go.Figure:
    """Load a persisted Plotly figure and apply dashboard family colors."""
    figure = pio.from_json(path.read_text(encoding="utf-8"))
    for trace in figure.data:
        family = str(getattr(trace, "name", "") or "").lower()
        color = BRAND.family_colors.get(family)
        if color is None:
            continue
        if isinstance(trace, go.Histogram):
            trace.marker.color = color
        elif isinstance(trace, (go.Box, go.Violin)):
            trace.marker.color = color
            trace.line.color = color
            if isinstance(trace, go.Violin):
                trace.fillcolor = color
        elif isinstance(trace, go.Scatter):
            if "lines" in (trace.mode or ""):
                trace.line.color = color
            if "markers" in (trace.mode or ""):
                trace.marker.color = color
    figure.update_layout(template=register_plotly_template())
    return figure


def render_gallery_figure(entry: dict[str, Any], key_prefix: str) -> None:
    """Render one interactive gallery figure with its chart explanation."""
    figure_id = str(entry.get("figure_id") or entry.get("id") or "figure")
    json_rel = str(entry.get("fig_json_path", ""))
    if not json_rel:
        st.error("This chart's interactive data is missing from the gallery.")
        return

    figure_path = PATHS.repo_root / json_rel
    try:
        figure = load_plotly_figure(figure_path)
    except (OSError, ValueError, TypeError, KeyError):
        _LOG.exception(
            "failed loading EDA figure",
            extra={"figure_id": figure_id, "figure_path": str(figure_path)},
        )
        st.error("This chart could not be loaded. Check the dashboard log for details.")
        return

    st.plotly_chart(
        figure,
        use_container_width=True,
        theme=None,
        key=f"{key_prefix}-{figure_id}",
    )
    explainer = get_explainer(str(entry.get("explainer_key", "")))
    if explainer is not None:
        render_explainer_expander(explainer)
