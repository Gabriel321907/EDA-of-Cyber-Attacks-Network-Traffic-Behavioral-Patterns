# FILE: dashboard/components/risk_gauge.py
"""Segmented arc risk gauge for the dashboard.

Renders a compact semi-circular gauge that visualises the composite
0–100 risk score from the hybrid engine. The arc is split into three
segments (BENIGN, SUSPICIOUS, MALICIOUS) whose boundaries come from
``config/config.yaml:hybrid.verdict_thresholds`` (30 / 70 by default).
The needle points at the current score and the value is drawn at the
centre of the arc.

The gauge is a Plotly figure so it inherits the professional "ceda"
template. Two entry points are provided:

* :func:`risk_gauge_figure` — pure figure factory (testable without
  Streamlit).
* :func:`render_risk_gauge` — Streamlit convenience that also draws
  the value label and the verdict chip beneath the figure.

Synopsis objective served: §5 (design system) + §4.13 dashboard page 08
(Prediction Console risk gauge) + §4.8 hybrid (composite 0–100 score).

Side effects: :func:`render_risk_gauge` writes to Streamlit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import plotly.graph_objects as go

from dashboard.theme.cyberpunk import BRAND, VERDICT_COLORS


# --------------------------------------------------------------------------- #
# Defaults
# --------------------------------------------------------------------------- #
_DEFAULT_THRESHOLDS: Mapping[str, float] = {
    "benign_max": 30.0,
    "suspicious_max": 70.0,
}


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GaugeThresholds:
    """Boundaries between the three risk segments.

    Attributes:
        benign_max: Highest score classified as BENIGN (inclusive).
        suspicious_max: Highest score classified as SUSPICIOUS (inclusive).
    """

    benign_max: float = 30.0
    suspicious_max: float = 70.0

    @classmethod
    def from_config(cls, config: Mapping[str, Any] | None = None) -> "GaugeThresholds":
        """Build from the project config.

        Args:
            config: Optional preloaded ``config/config.yaml`` mapping.

        Returns:
            A :class:`GaugeThresholds`.
        """
        block: dict[str, Any] = {}
        if config is not None:
            block = (config.get("hybrid", {}) or {}).get("verdict_thresholds", {}) or {}
        else:
            try:
                from src.utils.io import load_config

                block = (load_config().get("hybrid", {}) or {}).get(
                    "verdict_thresholds", {}
                ) or {}
            except Exception:  # noqa: BLE001
                block = {}
        return cls(
            benign_max=float(block.get("benign_max", _DEFAULT_THRESHOLDS["benign_max"])),
            suspicious_max=float(block.get("suspicious_max", _DEFAULT_THRESHOLDS["suspicious_max"])),
        )

    def verdict_for(self, score: float) -> str:
        """Return the verdict label for ``score``.

        Args:
            score: Risk score in ``[0, 100]``.

        Returns:
            ``"BENIGN"``, ``"SUSPICIOUS"`` or ``"MALICIOUS"``.
        """
        if score <= self.benign_max:
            return "BENIGN"
        if score <= self.suspicious_max:
            return "SUSPICIOUS"
        return "MALICIOUS"


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _arc_xy(radius: float,
            start_angle_deg: float,
            end_angle_deg: float,
            n: int = 80) -> tuple[list[float], list[float]]:
    """Return the ``(x, y)`` points of a circular arc.

    Args:
        radius: Arc radius.
        start_angle_deg: Starting angle in degrees (0 = right, 90 = up).
        end_angle_deg: Ending angle in degrees.
        n: Number of interpolated points.

    Returns:
        Tuple of x and y coordinate lists.
    """
    angles = [
        math.radians(start_angle_deg + (end_angle_deg - start_angle_deg) * i / (n - 1))
        for i in range(n)
    ]
    return (
        [radius * math.cos(a) for a in angles],
        [radius * math.sin(a) for a in angles],
    )


def _score_to_angle(score: float,
                    min_score: float = 0.0,
                    max_score: float = 100.0) -> float:
    """Map a risk score in ``[0, 100]`` to an arc angle in ``[0, 180]``.

    Args:
        score: Risk score.
        min_score: Minimum score (default 0).
        max_score: Maximum score (default 100).

    Returns:
        Angle in degrees where 0 = right (score = 0) and 180 = left
        (score = 100).
    """
    span = max(1e-9, float(max_score) - float(min_score))
    frac = (float(score) - float(min_score)) / span
    frac = max(0.0, min(1.0, frac))
    return 180.0 * frac


# --------------------------------------------------------------------------- #
# Figure factory
# --------------------------------------------------------------------------- #
def risk_gauge_figure(score: float,
                      thresholds: GaugeThresholds | None = None,
                      title: str = "Composite risk score") -> go.Figure:
    """Build the segmented arc gauge as a Plotly figure.

    Args:
        score: Risk score in ``[0, 100]``.
        thresholds: Segment boundaries. Defaults to 30 / 70.
        title: Figure title.

    Returns:
        A Plotly :class:`go.Figure`.
    """
    th = thresholds or GaugeThresholds()
    score = max(0.0, min(100.0, float(score)))

    benign_end = _score_to_angle(th.benign_max)
    suspicious_end = _score_to_angle(th.suspicious_max)
    needle_angle = _score_to_angle(score)

    fig = go.Figure()

    # Background arc (full 0–180°).
    bg_x, bg_y = _arc_xy(1.0, 0.0, 180.0)
    fig.add_trace(
        go.Scatter(
            x=bg_x, y=bg_y, mode="lines",
            line={"width": 26, "color": BRAND.color("grid")},
            hoverinfo="skip", showlegend=False,
        )
    )

    # Three coloured segments.
    for label, start, end, colour in (
        ("BENIGN", 0.0, benign_end, VERDICT_COLORS["BENIGN"]),
        ("SUSPICIOUS", benign_end, suspicious_end, VERDICT_COLORS["SUSPICIOUS"]),
        ("MALICIOUS", suspicious_end, 180.0, VERDICT_COLORS["MALICIOUS"]),
    ):
        if end <= start:
            continue
        xs, ys = _arc_xy(1.0, start, end)
        fig.add_trace(
            go.Scatter(
                x=xs, y=ys, mode="lines",
                line={"width": 22, "color": colour},
                name=label,
                hoverinfo="skip",
                showlegend=True,
            )
        )

    # Thin tick marks every 10 units.
    for i in range(0, 101, 10):
        angle = _score_to_angle(i)
        r_in = 0.86
        r_out = 0.80
        rad = math.radians(angle)
        fig.add_trace(
            go.Scatter(
                x=[r_out * math.cos(rad), r_in * math.cos(rad)],
                y=[r_out * math.sin(rad), r_in * math.sin(rad)],
                mode="lines",
                line={"width": 1, "color": BRAND.color("text_subtle")},
                hoverinfo="skip",
                showlegend=False,
            )
        )

    # Needle.
    rad = math.radians(needle_angle)
    needle_length = 0.78
    fig.add_trace(
        go.Scatter(
            x=[0.0, needle_length * math.cos(rad)],
            y=[0.0, needle_length * math.sin(rad)],
            mode="lines",
            line={"width": 4, "color": BRAND.color("text")},
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0.0], y=[0.0], mode="markers",
            marker={"size": 14, "color": BRAND.color("text")},
            hoverinfo="skip", showlegend=False,
        )
    )

    # Value annotation at the centre of the arc.
    verdict = th.verdict_for(score)
    colour = VERDICT_COLORS.get(verdict, BRAND.color("text"))
    fig.add_annotation(
        x=0.0, y=-0.28,
        text=(
            f"<span style='font-family:JetBrains Mono,monospace;"
            f"font-size:28px;color:{BRAND.color('text')};'>{score:.0f}</span>"
            f"<br><span style='color:{colour};font-size:12px;"
            f"letter-spacing:0.08em;font-weight:600;'>{verdict}</span>"
        ),
        showarrow=False,
        align="center",
    )

    fig.update_xaxes(visible=False, range=[-1.15, 1.15])
    fig.update_yaxes(visible=False, range=[-0.45, 1.15], scaleanchor="x")
    fig.update_layout(
        title=title,
        template="ceda",
        height=320,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
        legend={
            "orientation": "h",
            "y": -0.05,
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 10},
        },
        showlegend=True,
    )
    return fig


# --------------------------------------------------------------------------- #
# Streamlit
# --------------------------------------------------------------------------- #
def render_risk_gauge(score: float,
                      thresholds: GaugeThresholds | None = None,
                      title: str = "Composite risk score",
                      show_explainer: bool = True) -> None:
    """Render the gauge into the current Streamlit app.

    Args:
        score: Risk score in ``[0, 100]``.
        thresholds: Segment boundaries. Defaults to 30 / 70.
        title: Figure title.
        show_explainer: If ``True``, show the "About this chart" expander.

    Side effects:
        Writes into the current Streamlit app.
    """
    import streamlit as st

    fig = risk_gauge_figure(score, thresholds=thresholds, title=title)
    st.plotly_chart(fig, use_container_width=True, theme=None)
    if show_explainer:
        from dashboard.components.explainers import render_explainer_inline
        from dashboard.components.explainers import get_explainer
        from dashboard.components.explainers import ChartExplainer

        explainer = get_explainer("risk_gauge") or ChartExplainer(
            title="Composite risk score",
            what=(
                "A 0–100 score that blends the rule hits, the anomaly score, "
                "the model confidence and the family severity into a single "
                "number."
            ),
            why=(
                "The hybrid engine never shows a raw probability. Every verdict "
                "is accompanied by an interpretable risk score so analysts can "
                "prioritise alerts by severity, not by model confidence."
            ),
            how=(
                "0–30 = BENIGN, 30–70 = SUSPICIOUS, 70–100 = MALICIOUS "
                "(configurable in config/config.yaml). The needle points at "
                "the current score."
            ),
            objective="§4.8 hybrid risk score; §4.13 page 08",
        )
        render_explainer_inline(explainer)


__all__ = [
    "GaugeThresholds",
    "risk_gauge_figure",
    "render_risk_gauge",
]