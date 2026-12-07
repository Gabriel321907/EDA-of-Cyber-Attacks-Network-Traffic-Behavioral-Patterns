# FILE: dashboard/components/card.py
"""Reusable card and section primitives for the dashboard.

Provides:

* :func:`card` — a bordered panel with an optional title and subtitle.
* :func:`section` — a titled section with an optional divider.
* :func:`info_button` — an inline "About this chart" expander wired to
  the explainer registry.
* :func:`badge` — a small inline coloured badge for verdicts / families.
* :func:`two_column` — a two-column layout helper for chart + explanation.

All primitives write directly into the current Streamlit app
(``st.markdown(..., unsafe_allow_html=True)``), so they must be called
from a Streamlit context. Importing this module alone is safe.

The styles are provided by :mod:`dashboard.theme.cyberpunk`.

Synopsis objective served: §5 (design system) + §4.13 dashboard layout +
user requirement "each chart explained with a button if space is tight".

Side effects: writes to the current Streamlit app.
"""

from __future__ import annotations

import html
from typing import Any, Iterable, Mapping, Optional

import streamlit as st

from dashboard.components.explainers import (
    ChartExplainer,
    get_explainer,
    render_explainer_expander,
)
from dashboard.theme.cyberpunk import BRAND, VERDICT_COLORS


# --------------------------------------------------------------------------- #
# Card
# --------------------------------------------------------------------------- #
def card(title: Optional[str] = None,
         subtitle: Optional[str] = None,
         body_markdown: str = "",
         accent: Optional[str] = None) -> None:
    """Render a bordered panel with an optional title and body.

    Args:
        title: Optional card title.
        subtitle: Optional subtitle line shown under the title.
        body_markdown: Markdown body rendered inside the card.
        accent: Optional CSS colour used for the left border accent.
            Defaults to the brand primary colour.

    Side effects:
        Calls ``st.markdown`` with ``unsafe_allow_html=True``.
    """
    colour = accent or BRAND.color("primary")
    parts: list[str] = [
        f"<div class='ceda-card' style='border-left:3px solid {colour};'>",
    ]
    if title:
        parts.append(f"<h3>{html.escape(title)}</h3>")
    if subtitle:
        parts.append(
            f"<p style='color:{BRAND.color('text_muted')};font-size:12px;"
            f"margin:0 0 8px 0;'>{html.escape(subtitle)}</p>"
        )
    if body_markdown:
        parts.append(f"<div>{body_markdown}</div>")
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Section
# --------------------------------------------------------------------------- #
def section(title: str,
            subtitle: Optional[str] = None,
            divider: bool = True) -> None:
    """Render a section header with optional subtitle and divider.

    Args:
        title: Section title.
        subtitle: Optional subtitle.
        divider: If ``True``, draws a thin divider below the header.

    Side effects:
        Calls ``st.markdown``.
    """
    st.markdown(
        f"<h2 style='margin:8px 0 4px 0;font-size:20px;font-weight:600;'>"
        f"{html.escape(title)}</h2>",
        unsafe_allow_html=True,
    )
    if subtitle:
        st.markdown(
            f"<p style='color:{BRAND.color('text_muted')};font-size:13px;"
            f"margin:0 0 8px 0;'>{html.escape(subtitle)}</p>",
            unsafe_allow_html=True,
        )
    if divider:
        st.markdown(
            f"<hr style='border:none;border-top:1px solid "
            f"{BRAND.color('border')};margin:8px 0 16px 0;'/>",
            unsafe_allow_html=True,
        )


def page_header(title: str,
                    category: str,
                    subtitle: Optional[str] = None) -> None:
        """Render a prominent, consistently aligned page heading.

        Args:
            title: Human-readable page title.
            category: Short section label, such as ``"EXPLORATORY DATA ANALYSIS"``.
            subtitle: One-sentence description of the page.

        Side effects:
            Writes to the current Streamlit app.
        """
        subtitle_html = (
            f"<p class='ceda-page-subtitle'>{html.escape(subtitle)}</p>"
            if subtitle else ""
        )
        st.markdown(
            f"<header class='ceda-page-header'>"
            f"<p class='ceda-page-eyebrow'>{html.escape(category)}</p>"
            f"<h1 class='ceda-page-title'>{html.escape(title)}</h1>"
            f"{subtitle_html}</header>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Badge
# --------------------------------------------------------------------------- #
def badge(text: str,
          kind: str = "neutral",
          color_override: Optional[str] = None) -> str:
    """Return an HTML snippet for a coloured badge.

    Args:
        text: Badge text.
        kind: One of ``benign``, ``suspicious``, ``malicious``,
            ``neutral``. Ignored when ``color_override`` is set.
        color_override: Optional CSS colour override.

    Returns:
        An HTML string suitable for inline use. Does **not** render
        directly; callers wrap it inside a ``st.markdown`` call.
    """
    if color_override:
        bg = _hex_to_rgba(color_override, 0.14)
        return (
            f"<span class='ceda-chip' style='background:{bg};"
            f"color:{color_override};border:1px solid "
            f"{_hex_to_rgba(color_override, 0.4)};'>"
            f"{html.escape(text)}</span>"
        )
    key = kind.lower()
    if key not in {"benign", "suspicious", "malicious"}:
        key = "benign" if kind.upper() == "BENIGN" else key
    css_class = key if key in {"benign", "suspicious", "malicious"} else "benign"
    return f"<span class='ceda-chip {css_class}'>{html.escape(text)}</span>"


def verdict_badge(verdict: str) -> str:
    """Return a badge HTML snippet for a verdict string.

    Args:
        verdict: ``BENIGN``, ``SUSPICIOUS`` or ``MALICIOUS``.

    Returns:
        HTML snippet.
    """
    key = verdict.upper()
    kind = key.lower() if key in {"BENIGN", "SUSPICIOUS", "MALICIOUS"} else "benign"
    return badge(key, kind=kind)


# --------------------------------------------------------------------------- #
# Info button
# --------------------------------------------------------------------------- #
def info_button(explainer_key: str,
                container_height: Optional[int] = None) -> None:
    """Render an "About this chart" expander wired to the explainer registry.

    If the key is not found in the registry, this function is a no-op
    (a missing explainer is a documentation bug, not a runtime error, so
    we do not raise).

    Args:
        explainer_key: The explainer key (e.g. ``"univariate.histogram.dur"``).
        container_height: Optional pixel height for the expander body.

    Side effects:
        Writes into the current Streamlit app.
    """
    explainer = get_explainer(explainer_key)
    if explainer is None:
        return
    render_explainer_expander(explainer, container_height=container_height)


# --------------------------------------------------------------------------- #
# Chart + explanation helper
# --------------------------------------------------------------------------- #
def chart_with_explainer(figure: Any,
                         explainer_key: str,
                         caption: Optional[str] = None,
                         use_container_width: bool = True,
                         show_info_button: bool = True) -> None:
    """Render a Plotly figure with an inline caption and info button.

    Args:
        figure: A Plotly ``Figure``.
        explainer_key: Registry key for the explainer.
        caption: Optional caption shown under the figure.
        use_container_width: Forwarded to ``st.plotly_chart``.
        show_info_button: If ``True``, render the info expander next to
            the figure.

    Side effects:
        Writes into the current Streamlit app.
    """
    st.plotly_chart(
        figure,
        use_container_width=use_container_width,
        theme=None,
    )
    if caption:
        st.markdown(
            f"<p style='color:{BRAND.color('text_muted')};font-size:12px;"
            f"margin:0 0 12px 0;'>{html.escape(caption)}</p>",
            unsafe_allow_html=True,
        )
    if show_info_button:
        info_button(explainer_key)


# --------------------------------------------------------------------------- #
# Two-column layout
# --------------------------------------------------------------------------- #
def two_column(left_ratio: float = 0.68,
               right_ratio: float = 0.32) -> tuple[Any, Any]:
    """Return a two-column Streamlit layout ``(left, right)``.

    Args:
        left_ratio: Width fraction of the left column.
        right_ratio: Width fraction of the right column.

    Returns:
        Tuple of two Streamlit column containers.

    Side effects:
        Creates columns in the current Streamlit app.
    """
    total = float(left_ratio) + float(right_ratio)
    if total <= 0:
        raise ValueError("column ratios must be positive")
    return st.columns([float(left_ratio) / total, float(right_ratio) / total])


# --------------------------------------------------------------------------- #
# List renderer
# --------------------------------------------------------------------------- #
def bullet_list(items: Iterable[str], style: str = "muted") -> None:
    """Render an unordered list of strings as HTML bullets.

    Args:
        items: Iterable of bullet strings (Markdown is escaped).
        style: ``"muted"`` (default) or ``"text"`` — picks a colour.

    Side effects:
        Writes into the current Streamlit app.
    """
    colour = BRAND.color("text_muted" if style == "muted" else "text")
    entries = "".join(
        f"<li style='margin:2px 0;color:{colour};'>{html.escape(str(item))}</li>"
        for item in items
    )
    st.markdown(
        f"<ul style='padding-left:18px;margin:4px 0;'>{entries}</ul>",
        unsafe_allow_html=True,
    )


# --------------------------------------------------------------------------- #
# Key-value grid
# --------------------------------------------------------------------------- #
def kv_grid(pairs: Mapping[str, Any], columns: int = 2) -> None:
    """Render a ``key -> value`` grid.

    Args:
        pairs: Mapping of label to value.
        columns: Number of columns (1 or 2).

    Side effects:
        Writes into the current Streamlit app.
    """
    if columns not in (1, 2):
        raise ValueError("columns must be 1 or 2")
    items = list(pairs.items())
    if columns == 1:
        for key, value in items:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:4px 0;border-bottom:1px solid {BRAND.color('grid')};'>"
                f"<span style='color:{BRAND.color('text_muted')};font-size:12px;'>"
                f"{html.escape(str(key))}</span>"
                f"<span style='font-family:\"JetBrains Mono\",monospace;"
                f"font-size:12px;'>{html.escape(str(value))}</span></div>",
                unsafe_allow_html=True,
            )
        return
    rows = (len(items) + 1) // 2
    left = st.container()
    right = st.container()
    col_left, col_right = st.columns(2)
    with col_left:
        for key, value in items[:rows]:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:4px 0;border-bottom:1px solid {BRAND.color('grid')};'>"
                f"<span style='color:{BRAND.color('text_muted')};font-size:12px;'>"
                f"{html.escape(str(key))}</span>"
                f"<span style='font-family:\"JetBrains Mono\",monospace;"
                f"font-size:12px;'>{html.escape(str(value))}</span></div>",
                unsafe_allow_html=True,
            )
    with col_right:
        for key, value in items[rows:]:
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:4px 0;border-bottom:1px solid {BRAND.color('grid')};'>"
                f"<span style='color:{BRAND.color('text_muted')};font-size:12px;'>"
                f"{html.escape(str(key))}</span>"
                f"<span style='font-family:\"JetBrains Mono\",monospace;"
                f"font-size:12px;'>{html.escape(str(value))}</span></div>",
                unsafe_allow_html=True,
            )
    # ``left`` / ``right`` containers were created for future use; avoid
    # shadow warnings by explicit deletion.
    del left, right


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #
def _hex_to_rgba(hex_colour: str, alpha: float) -> str:
    """Convert a ``#RRGGBB`` string to an ``rgba(...)`` CSS colour.

    Args:
        hex_colour: Hex colour string (with leading ``#``).
        alpha: Opacity in ``[0, 1]``.

    Returns:
        CSS colour string.
    """
    value = hex_colour.lstrip("#")
    if len(value) == 3:
        value = "".join(c * 2 for c in value)
    try:
        r = int(value[0:2], 16)
        g = int(value[2:4], 16)
        b = int(value[4:6], 16)
    except (ValueError, IndexError):
        r = g = b = 128
    return f"rgba({r},{g},{b},{alpha:.2f})"


__all__ = [
    "card",
    "section",
    "page_header",
    "badge",
    "verdict_badge",
    "info_button",
    "chart_with_explainer",
    "two_column",
    "bullet_list",
    "kv_grid",
]