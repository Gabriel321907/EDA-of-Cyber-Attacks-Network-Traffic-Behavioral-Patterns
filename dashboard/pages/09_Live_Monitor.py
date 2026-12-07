# FILE: dashboard/pages/09_Live_Monitor.py
"""Live Monitor page.

Simulated streaming view of the hybrid engine. A background loop pulls
random rows from the validation split, scores them through the same code
path the ``/predict`` endpoint uses, and pushes the resulting verdicts
into an in-memory ring buffer. The page renders:

* a **live KPIs row** — flows/sec, total processed, verdict counts,
  current drift score;
* a **rolling alert feed** — the latest N verdicts with their packet
  labels and narratives, colour-coded by verdict;
* a **PSI drift panel** — a per-feature population stability index
  between the streaming window and the training distribution, flagged
  when above the threshold in ``config/config.yaml``;
* a **terminal log panel** — the last 200 events emitted by the page
  (:class:`LogPanel` from :mod:`dashboard.components.terminal_log`);
* **controls** — start / stop, flows per second, sample size, and a
  "clear feed" button.

The simulation is fully deterministic given a seed so the page is
reproducible across screenshots. It is only active while the page is
open; closing the page stops the simulation.

Synopsis objective served: §4.13 page 09 (Live Monitor) + §9 (drift
monitor) + user requirement "live monitor with alert feed and drift
watch".

Side effects: reads data/processed/val.parquet once; writes to
Streamlit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from dashboard.components.card import (
    bullet_list,
    card,
    page_header,
    two_column,
)
from dashboard.components.explainers import get_explainer, render_explainer_expander
from dashboard.components.plotly_helpers import bar_chart, line_chart
from dashboard.components.terminal_log import LogEntry, LogPanel
from dashboard.theme.cyberpunk import BRAND, VERDICT_COLORS
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.live_monitor")

_BUFFER_SIZE = 500
_LOG_BUFFER = 200


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class Alert:
    """A single scored flow in the live feed.

    Attributes:
        packet_label: Short tag.
        verdict: ``BENIGN`` / ``SUSPICIOUS`` / ``MALICIOUS``.
        risk_score: 0–100.
        family: Predicted family.
        label: Predicted canonical label.
        confidence: Model posterior.
        narrative: Optional one-paragraph narrative.
        timestamp: ISO-8601 timestamp.
    """

    packet_label: str
    verdict: str
    risk_score: int
    family: str
    label: str
    confidence: float
    narrative: str = ""
    timestamp: str = ""


@dataclass
class DriftResult:
    """Drift of a feature between the streaming window and the training set.

    Attributes:
        feature: Feature name.
        psi: Population stability index.
        flagged: Whether PSI exceeded the configured threshold.
    """

    feature: str
    psi: float
    flagged: bool


@dataclass
class LiveState:
    """Persistent (in-session) state for the live monitor.

    Attributes:
        alerts: Latest alert buffer.
        stream_window: Buffer of recently scored feature vectors.
        processed: Total number of processed flows.
        started_at: Monotonic start time.
        log: The log panel.
        running: Whether the simulation is running.
    """

    alerts: list[Alert] = field(default_factory=list)
    stream_window: list[dict[str, float]] = field(default_factory=list)
    processed: int = 0
    started_at: float = 0.0
    log: LogPanel = field(default_factory=lambda: LogPanel(max_entries=_LOG_BUFFER))
    running: bool = False


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
_STATE_KEY = "ceda.live_monitor"


def _state() -> LiveState:
    """Return the singleton :class:`LiveState` for this session.

    Returns:
        The live monitor state.
    """
    if _STATE_KEY not in st.session_state:
        st.session_state[_STATE_KEY] = LiveState()
    state = st.session_state[_STATE_KEY]
    if not isinstance(state, LiveState):
        state = LiveState()
        st.session_state[_STATE_KEY] = state
    return state


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _load_validation() -> pd.DataFrame | None:
    """Load a sample of the validation frame.

    Returns:
        DataFrame or ``None`` if the file is missing.
    """
    from config.paths import PATHS

    path = PATHS.data_processed / "val.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("val load failed", extra={"error": str(exc)})
        return None
    return df


@st.cache_resource(show_spinner=False)
def _load_training_reference() -> pd.DataFrame | None:
    """Load a 1 000-row sample of the training frame for PSI.

    Returns:
        DataFrame or ``None`` if unavailable.
    """
    from config.paths import PATHS

    path = PATHS.data_processed / "train.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if len(df) > 1_000:
            df = df.sample(n=1_000, random_state=1337)
        return df.reset_index(drop=True)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("train load failed", extra={"error": str(exc)})
        return None


@st.cache_resource(show_spinner=False)
def _load_features() -> list[str]:
    """Return the active feature list.

    Returns:
        Ordered feature names.
    """
    try:
        from src.features.registry import load_active_features

        return load_active_features()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("feature set unavailable", extra={"error": str(exc)})
        return []


# --------------------------------------------------------------------------- #
# Population stability index
# --------------------------------------------------------------------------- #
def _population_stability_index(reference: np.ndarray,
                                current: np.ndarray,
                                n_bins: int = 10) -> float:
    """Return the population stability index between two distributions.

    Args:
        reference: 1-D reference array.
        current: 1-D current array.
        n_bins: Number of quantile bins.

    Returns:
        PSI value (0 = identical, < 0.1 stable, 0.1–0.25 moderate,
        > 0.25 flagged). Returns 0 if either array is empty.
    """
    if reference.size == 0 or current.size == 0:
        return 0.0
    edges = np.quantile(reference, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_hist, _ = np.histogram(reference, bins=edges)
    cur_hist, _ = np.histogram(current, bins=edges)
    ref_pct = np.clip(ref_hist / max(1, ref_hist.sum()), 1e-4, 1.0)
    cur_pct = np.clip(cur_hist / max(1, cur_hist.sum()), 1e-4, 1.0)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def _compute_drift(state: LiveState,
                   reference: pd.DataFrame | None,
                   features: list[str],
                   threshold: float = 0.20) -> list[DriftResult]:
    """Compute PSI drift for the top-10 features.

    Args:
        state: Live monitor state.
        reference: Training reference DataFrame.
        features: Active feature list.
        threshold: PSI threshold for flagging.

    Returns:
        List of :class:`DriftResult`, sorted by PSI descending.
    """
    if reference is None or not features or not state.stream_window:
        return []
    current = pd.DataFrame(state.stream_window)
    results: list[DriftResult] = []
    for feature in features[:10]:
        if feature not in reference.columns or feature not in current.columns:
            continue
        ref_vals = pd.to_numeric(reference[feature], errors="coerce").dropna().to_numpy()
        cur_vals = pd.to_numeric(current[feature], errors="coerce").dropna().to_numpy()
        psi = _population_stability_index(ref_vals, cur_vals)
        results.append(
            DriftResult(
                feature=str(feature),
                psi=psi,
                flagged=psi >= float(threshold),
            )
        )
    results.sort(key=lambda r: -r.psi)
    return results


# --------------------------------------------------------------------------- #
# Simulation step
# --------------------------------------------------------------------------- #
def _score_one(state: LiveState,
               df: pd.DataFrame,
               features: list[str],
               rng: np.random.Generator) -> None:
    """Score a single random row and append the result to ``state``.

    Args:
        state: Live monitor state.
        df: Source DataFrame.
        features: Active features.
        rng: Seeded RNG.

    Side effects:
        Updates :class:`LiveState`.
    """
    if df.empty:
        return
    idx = int(rng.integers(0, len(df)))
    row = df.iloc[idx]
    try:
        from api.deps import warmup
        from api.routes.predict import _score_frame as score

        state_obj = warmup()
        if not state_obj.warm:
            return
        frame = pd.DataFrame(
            [{f: float(row.get(f, 0.0)) for f in features}],
            columns=features,
        )
        response = score(state_obj, frame, explain=True)[0]
    except Exception as exc:  # noqa: BLE001
        state.log.append(
            LogEntry.now("ERROR", f"scoring failed: {exc}", source="live")
        )
        return
    alert = Alert(
        packet_label=response.packet_label,
        verdict=response.verdict,
        risk_score=int(response.risk_score),
        family=response.family,
        label=response.label,
        confidence=float(response.confidence),
        narrative=(response.narrative.full_text if response.narrative else ""),
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    state.alerts.append(alert)
    if len(state.alerts) > _BUFFER_SIZE:
        state.alerts = state.alerts[-_BUFFER_SIZE:]
    state.stream_window.append({f: float(row.get(f, 0.0)) for f in features})
    if len(state.stream_window) > 200:
        state.stream_window = state.stream_window[-200:]
    state.processed += 1
    level = "INFO" if alert.verdict == "BENIGN" else "WARN" if alert.verdict == "SUSPICIOUS" else "ERROR"
    state.log.append(
        LogEntry.now(level, f"{alert.packet_label} · risk {alert.risk_score}",
                     source="live")
    )


def _run_steps(state: LiveState,
               df: pd.DataFrame,
               features: list[str],
               n_steps: int,
               seed: int = 1337) -> None:
    """Run ``n_steps`` simulated flows.

    Args:
        state: Live monitor state.
        df: Source DataFrame.
        features: Active features.
        n_steps: Number of steps.
        seed: Base seed; combined with the current processed count so
            that repeated calls are deterministic given the sequence.

    Side effects:
        Updates :class:`LiveState`.
    """
    rng = np.random.default_rng(seed + state.processed)
    for _ in range(int(n_steps)):
        _score_one(state, df, features, rng)


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _render_controls(state: LiveState,
                     df: pd.DataFrame | None,
                     features: list[str]) -> tuple[int, float, bool]:
    """Render the control panel.

    Args:
        state: Live monitor state.
        df: Source DataFrame.
        features: Active features.

    Returns:
        Tuple ``(steps, interval_seconds, running)``.
    """
    left, right = two_column(0.4, 0.6)
    with left:
        running = st.toggle("Simulation running", value=state.running, key="live.running")
    with right:
        steps = st.slider("Flows per tick", min_value=1, max_value=20, value=5)
        interval = st.slider("Tick interval (s)", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
    if st.button("Clear feed", key="live.clear"):
        state.alerts.clear()
        state.stream_window.clear()
        state.processed = 0
        state.log.clear()
        st.rerun()
    if not running:
        st.caption("Simulation paused. Toggle 'Simulation running' to start.")
    return int(steps), float(interval), bool(running)


def _render_kpis(state: LiveState) -> None:
    """Render the live KPI row.

    Args:
        state: Live monitor state.

    Side effects:
        Writes to Streamlit.
    """
    total = len(state.alerts)
    counts: dict[str, int] = {"BENIGN": 0, "SUSPICIOUS": 0, "MALICIOUS": 0}
    for alert in state.alerts:
        counts[alert.verdict] = counts.get(alert.verdict, 0) + 1
    elapsed = max(0.01, time.monotonic() - state.started_at) if state.started_at else 1.0
    cols = st.columns(4)
    kpis = [
        ("Processed", f"{state.processed:,}", f"{state.processed / elapsed:.1f} flows/s"),
        ("Benign", f"{counts['BENIGN']:,}", "flow classified as benign"),
        ("Suspicious", f"{counts['SUSPICIOUS']:,}", "flow flagged for review"),
        ("Malicious", f"{counts['MALICIOUS']:,}", "flow flagged as malicious"),
    ]
    for col, (label, value, delta) in zip(cols, kpis):
        with col:
            st.markdown(
                f"<div class='ceda-kpi'><div class='label'>{label}</div>"
                f"<div class='value'>{value}</div>"
                f"<div class='delta'>{delta}</div></div>",
                unsafe_allow_html=True,
            )
    if total and total < state.processed:
        st.caption(
            f"Showing the most recent {total} of {state.processed:,} processed flows."
        )


def _render_alert_feed(state: LiveState) -> None:
    """Render the rolling alert feed.

    Args:
        state: Live monitor state.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:16px 0 6px 0;font-size:16px;font-weight:600;'>"
        f"Alert feed</h3>",
        unsafe_allow_html=True,
    )
    if not state.alerts:
        st.info("No alerts yet — start the simulation to populate the feed.")
        return
    recent = list(reversed(state.alerts[-25:]))
    for alert in recent:
        verdict = alert.verdict
        colour = VERDICT_COLORS.get(verdict, BRAND.color("text"))
        narrative = alert.narrative or ""
        st.markdown(
            f"<div class='ceda-card' style='border-left:3px solid {colour};"
            f"padding:10px 14px;margin-bottom:6px;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center;'>"
            f"<span class='ceda-chip {verdict.lower()}'>{verdict}</span>"
            f"<span style='font-family:JetBrains Mono,monospace;font-size:12px;"
            f"color:{BRAND.color('text')};'>{alert.packet_label}</span>"
            f"<span style='font-size:11px;color:{BRAND.color('text_muted')};'>"
            f"risk {alert.risk_score} · conf {alert.confidence:.2f} · "
            f"family {alert.family}</span>"
            f"<span style='font-size:11px;color:{BRAND.color('text_subtle')};'>"
            f"{alert.timestamp}</span>"
            f"</div>"
            + (
                f"<div style='font-size:12px;color:{BRAND.color('text_muted')};"
                f"margin-top:6px;'>{narrative[:320]}{'…' if len(narrative) > 320 else ''}</div>"
                if narrative else ""
            )
            + "</div>",
            unsafe_allow_html=True,
        )


def _render_drift(state: LiveState,
                  drift: list[DriftResult]) -> None:
    """Render the PSI drift panel.

    Args:
        state: Live monitor state.
        drift: Computed :class:`DriftResult` list.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:16px 0 6px 0;font-size:16px;font-weight:600;'>"
        f"Drift watch (population stability index)</h3>",
        unsafe_allow_html=True,
    )
    if not drift:
        st.info(
            "Drift is computed once the streaming window has data. "
            "Start the simulation to populate the window."
        )
        return
    rows = [
        {"feature": d.feature, "psi": float(d.psi),
         "status": "flagged" if d.flagged else "stable"}
        for d in drift
    ]
    flagged = sum(1 for d in drift if d.flagged)
    fig = bar_chart(
        rows, x="feature", y="psi", title="PSI per feature (last 200 rows)",
        horizontal=True, height=360,
    )
    fig.add_vline(x=0.20, line={"dash": "dash", "color": BRAND.color("danger")})
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption(
        f"{flagged} feature(s) above the 0.20 PSI threshold — higher values "
        "mean the streaming distribution is drifting away from the training set."
    )
    explainer = get_explainer("live.psi")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Live Monitor page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Live monitoring",
        "DETECTION",
        "Follow simulated traffic, recent alerts, and changes in data behavior.",
    )

    state = _state()
    if state.started_at == 0.0:
        state.started_at = time.monotonic()

    df = _load_validation()
    features = _load_features()
    if df is None or not features:
        card(
            title="Live Monitor is not available",
            subtitle="Run pipelines/02_clean.py, 04_features.py and the training pipelines first",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "The Live Monitor reads <code>data/processed/val.parquet</code> "
                "and scores each row through the hybrid engine. It needs a "
                "warmed model state; run the training pipelines and the "
                "evaluate pipeline, then reload.</p>"
            ),
        )
        return
    present = [f for f in features if f in df.columns]
    if not present:
        st.warning("No active feature is present in the validation frame.")
        return

    steps, interval, running = _render_controls(state, df, present)
    state.running = running

    _render_kpis(state)

    top_left, top_right = two_column(0.55, 0.45)
    with top_left:
        _render_alert_feed(state)
    with top_right:
        _render_drift(
            state,
            _compute_drift(state, _load_training_reference(), present, threshold=0.20),
        )
        state.log.render(title="Event log", min_level="INFO", show_counts=True)

    if running:
        _run_steps(state, df, present, n_steps=steps)
        time.sleep(interval)
        st.rerun()

    with st.expander("How this page works", expanded=False):
        bullet_list(
            [
                "Each tick scores `steps` random rows from the validation split through the hybrid engine.",
                "The alert feed shows the most recent 25 flows; the buffer keeps the last 500.",
                "Drift is measured with the population stability index (PSI) over the last 200 rows and the training reference.",
                "PSI < 0.10 is stable, 0.10–0.25 is moderate, > 0.25 is flagged. The default flag threshold is 0.20.",
                "The event log accumulates the last 200 events from this session.",
            ],
            style="muted",
        )


__all__ = ["render"]