# FILE: dashboard/components/plotly_helpers.py
"""Plotly helpers for the dashboard.

Small wrappers that make Plotly figures consistent with the professional
"ceda" template (:mod:`dashboard.theme.cyberpunk`) and add the
conveniences the pages need:

* :func:`empty_figure` — a neutral placeholder when data is missing.
* :func:`style_figure` — applies the "ceda" template and the dashboard's
  margins/legend/height defaults.
* :func:`family_colour_map` / :func:`verdict_colour_map` — stable colour
  maps that match the theme.
* :func:`render` — renders a figure into Streamlit with the option to
  hide the Plotly toolbar.
* :func:`bar_chart` / :func:`line_chart` / :func:`pie_chart` — quick
  factories for common chart types so pages stay short.

All factories return :class:`plotly.graph_objects.Figure` instances so
they can be tested without Streamlit. Only :func:`render` touches the
Streamlit runtime.

Synopsis objective served: §5 dashboard design + §4.13 pages.

Side effects: :func:`render` writes to Streamlit; everything else is
pure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

import plotly.graph_objects as go
import plotly.express as px

from dashboard.theme.cyberpunk import (
    BRAND,
    FAMILY_COLORS,
    VERDICT_COLORS,
    family_sequence,
    register_plotly_template,
)


# --------------------------------------------------------------------------- #
# Colour maps
# --------------------------------------------------------------------------- #
def family_colour_map() -> dict[str, str]:
    """Return the family → colour map.

    Returns:
        Dict of family ids to hex colours.
    """
    return dict(FAMILY_COLORS)


def verdict_colour_map() -> dict[str, str]:
    """Return the verdict → colour map.

    Returns:
        Dict of verdict strings to hex colours.
    """
    return dict(VERDICT_COLORS)


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def empty_figure(message: str = "No data available",
                 title: str = "",
                 height: int = 320) -> go.Figure:
    """Return a placeholder figure with a centred message.

    Args:
        message: Text shown in the centre of the figure.
        title: Optional figure title.
        height: Figure height in pixels.

    Returns:
        A Plotly :class:`go.Figure`.
    """
    register_plotly_template()
    fig = go.Figure()
    fig.add_annotation(
        x=0.5, y=0.5, xref="paper", yref="paper",
        text=message, showarrow=False,
        font={"size": 14, "color": BRAND.color("text_muted")},
        align="center",
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(title=title, height=height, template="ceda")
    return fig


def style_figure(fig: go.Figure,
                 title: str | None = None,
                 height: int | None = None,
                 show_legend: bool = True) -> go.Figure:
    """Apply dashboard defaults to ``fig``.

    Args:
        fig: The figure to style.
        title: Optional title override.
        height: Optional height override.
        show_legend: Whether to display the legend.

    Returns:
        The same figure, modified.
    """
    register_plotly_template()
    fig.update_layout(
        template="ceda",
        showlegend=bool(show_legend),
    )
    if title is not None:
        fig.update_layout(title=title)
    if height is not None:
        fig.update_layout(height=int(height))
    return fig


def bar_chart(data: Iterable[Mapping[str, Any]] | Any,
              x: str,
              y: str,
              title: str = "",
              colour_map: Mapping[str, str] | None = None,
              colour: str | None = None,
              horizontal: bool = False,
              show_values: bool = False,
              height: int | None = None) -> go.Figure:
    """Return a styled bar chart.

    Args:
        data: A pandas DataFrame or list of mappings.
        x: X-axis field name.
        y: Y-axis field name.
        title: Optional chart title.
        colour_map: Optional mapping used to colour the bars by ``x``.
        colour: Single colour for all bars (ignored if ``colour_map`` is
            set).
        horizontal: If ``True``, swap axes.
        show_values: If ``True``, annotate each bar with its value.
        height: Optional height override.

    Returns:
        A styled Plotly :class:`go.Figure`.
    """
    register_plotly_template()
    if isinstance(data, Mapping) or hasattr(data, "to_dict"):
        records = list(data) if not hasattr(data, "to_dict") else data.to_dict("records")
    else:
        records = list(data)

    x_values = [r[x] for r in records]
    y_values = [r[y] for r in records]

    category_values = y_values if horizontal else x_values
    colours: list[str] = []
    if colour_map:
        colours = [
            colour_map.get(str(v), BRAND.color("primary"))
            for v in category_values
        ]
    elif colour:
        colours = [colour] * len(category_values)
    else:
        colours = [BRAND.color("primary")] * len(category_values)

    if horizontal:
        bar = go.Bar(x=x_values, y=y_values, orientation="h",
                     marker={"color": colours})
    else:
        bar = go.Bar(x=x_values, y=y_values, marker={"color": colours})

    fig = go.Figure(data=[bar])
    fig.update_layout(
        title=title,
        template="ceda",
        xaxis_title=x,
        yaxis_title=y,
        height=int(height) if height else 360,
        showlegend=False,
    )
    if show_values:
        values = x_values if horizontal else y_values
        texts = [
            f"{value:,.2f}" if isinstance(value, float) else f"{value:,}"
            for value in values
        ]
        fig.update_traces(text=texts, textposition="outside")
    return fig


def line_chart(data: Iterable[Mapping[str, Any]] | Any,
               x: str,
               y: str,
               title: str = "",
               group: str | None = None,
               colour_map: Mapping[str, str] | None = None,
               height: int | None = None) -> go.Figure:
    """Return a styled line chart.

    Args:
        data: A pandas DataFrame or list of mappings.
        x: X-axis field name.
        y: Y-axis field name.
        title: Optional chart title.
        group: Optional field name used to draw one line per group.
        colour_map: Optional mapping ``group_value -> colour``.
        height: Optional height override.

    Returns:
        A styled Plotly :class:`go.Figure`.
    """
    register_plotly_template()
    if isinstance(data, Mapping) or hasattr(data, "to_dict"):
        records = list(data) if not hasattr(data, "to_dict") else data.to_dict("records")
    else:
        records = list(data)

    fig = go.Figure()
    if group is None:
        fig.add_trace(
            go.Scatter(
                x=[r[x] for r in records],
                y=[r[y] for r in records],
                mode="lines",
                line={"width": 2, "color": BRAND.color("primary")},
                name=title or y,
            )
        )
    else:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for row in records:
            groups.setdefault(str(row[group]), []).append(row)
        ordered = list(groups.keys())
        colours = (
            [colour_map.get(g, BRAND.color("primary")) for g in ordered]
            if colour_map else family_sequence(ordered)
        )
        for group_value, colour in zip(ordered, colours):
            rows = groups[group_value]
            fig.add_trace(
                go.Scatter(
                    x=[r[x] for r in rows],
                    y=[r[y] for r in rows],
                    mode="lines",
                    line={"width": 2, "color": colour},
                    name=group_value,
                )
            )
    fig.update_layout(
        title=title,
        template="ceda",
        xaxis_title=x,
        yaxis_title=y,
        height=int(height) if height else 360,
        legend={"orientation": "h", "y": -0.2},
    )
    return fig


def pie_chart(data: Iterable[Mapping[str, Any]] | Any,
              values: str,
              names: str,
              title: str = "",
              colour_map: Mapping[str, str] | None = None,
              height: int | None = None) -> go.Figure:
    """Return a styled donut chart.

    Args:
        data: A pandas DataFrame or list of mappings.
        values: Field name for the slice values.
        names: Field name for the slice labels.
        title: Optional chart title.
        colour_map: Optional mapping ``name -> colour``.
        height: Optional height override.

    Returns:
        A styled Plotly :class:`go.Figure`.
    """
    register_plotly_template()
    if isinstance(data, Mapping) or hasattr(data, "to_dict"):
        records = list(data) if not hasattr(data, "to_dict") else data.to_dict("records")
    else:
        records = list(data)
    labels = [str(r[names]) for r in records]
    values_list = [float(r[values]) for r in records]
    colours = (
        [colour_map.get(label, BRAND.color("primary")) for label in labels]
        if colour_map else family_sequence(labels)
    )
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values_list,
                hole=0.62,
                marker={"colors": colours, "line": {"color": BRAND.color("bg"), "width": 2}},
                textinfo="percent",
                insidetextorientation="radial",
                hovertemplate="%{label}<br>%{value:,} (%{percent})<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=title,
        template="ceda",
        height=int(height) if height else 360,
        legend={"orientation": "h", "y": -0.08, "x": 0.5, "xanchor": "center"},
        uniformtext_minsize=11,
        uniformtext_mode="hide",
        margin={"l": 24, "r": 24, "t": 58, "b": 72},
    )
    return fig


# --------------------------------------------------------------------------- #
# Streamlit render
# --------------------------------------------------------------------------- #
def render(figure: go.Figure,
           height: int | None = None,
           use_container_width: bool = True,
           show_toolbar: bool = False) -> None:
    """Render a Plotly figure into Streamlit.

    Args:
        figure: The Plotly figure.
        height: Optional height override.
        use_container_width: Forwarded to ``st.plotly_chart``.
        show_toolbar: Whether to keep the Plotly toolbar visible.

    Side effects:
        Writes into the current Streamlit app.
    """
    import streamlit as st

    config: dict[str, Any] = {"displayModeBar": bool(show_toolbar)}
    if height is not None:
        figure.update_layout(height=int(height))
    st.plotly_chart(
        figure,
        use_container_width=use_container_width,
        config=config,
        theme=None,
    )


__all__ = [
    "family_colour_map",
    "verdict_colour_map",
    "empty_figure",
    "style_figure",
    "bar_chart",
    "line_chart",
    "pie_chart",
    "render",
]