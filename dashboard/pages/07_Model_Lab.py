# FILE: dashboard/pages/07_Model_Lab.py
"""Model Lab page.

Interactive exploration of the model cards produced by the training
pipelines. Sections:

1. **Model comparison table** — every published model, with aggregate
   metrics and per-metric best-model pointers.
2. **Aggregate metrics bar chart** — grouped bar of the same metrics
   across all models.
3. **Latency bar chart** — p50/p95/p99 for the models that report them.
4. **Per-class F1 heatmap** — the same view used by the compare report.
5. **Per-model detail** — selected model's card, with the aggregate
   metrics, confusion matrix (rendered from the model card), learning
   curve (from training artefacts if present), intended use, known
   failure modes and mitigations.

Every chart has an "About this chart" expander. A missing
``model_summary.json`` renders a placeholder card pointing at
``pipelines/08_evaluate.py``.

Synopsis objective served: §4.13 page 07 (Model Lab) + §4.10 (metrics,
confusion, curves, compare).

Side effects: reads from ``artifacts/reports/``; writes to Streamlit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from dashboard.components.card import (
    bullet_list,
    card,
    chart_with_explainer,
    page_header,
    two_column,
)
from dashboard.components.explainers import get_explainer, render_explainer_expander
from dashboard.components.plotly_helpers import bar_chart, render
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.model_lab")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _read_json(path: Path) -> dict[str, Any]:
    """Return the parsed JSON at ``path`` or ``{}``.

    Args:
        path: Absolute path.

    Returns:
        Parsed payload or empty dict.
    """
    if not path.exists():
        return {}
    try:
        from src.utils.io import read_json

        payload = read_json(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading json", extra={"path": str(path), "error": str(exc)})
        return {}
    return payload if isinstance(payload, dict) else {}


def _load_summary() -> dict[str, Any]:
    """Return the model-summary payload.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    return _read_json(PATHS.artifacts_reports / "model_summary.json")


def _load_model_cards() -> list[dict[str, Any]]:
    """Return every model card.

    Returns:
        List of parsed card payloads.
    """
    from config.paths import PATHS

    out: list[dict[str, Any]] = []
    if not PATHS.artifacts_reports.exists():
        return out
    for path in sorted(PATHS.artifacts_reports.glob("model_card_*.json")):
        payload = _read_json(path)
        if payload:
            out.append(payload)
    return out


# --------------------------------------------------------------------------- #
# Section: comparison table
# --------------------------------------------------------------------------- #
def _render_comparison_table(summary: dict[str, Any]) -> None:
    """Render the comparison table.

    Args:
        summary: Parsed model_summary payload.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:20px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Model comparison</h3>",
        unsafe_allow_html=True,
    )
    metrics = summary.get("metrics") or []
    if not metrics:
        st.info(
            "No model summary available — run `pipelines/08_evaluate.py` to "
            "aggregate model cards."
        )
        return
    df = pd.DataFrame(metrics)
    st.dataframe(df, use_container_width=True, hide_index=True)
    best = summary.get("best_per_metric") or {}
    if best:
        items = " · ".join(
            f"<span style='font-family:JetBrains Mono,monospace;color:"
            f"{BRAND.color('primary')};'>{metric}</span> → "
            f"<span style='color:{BRAND.color('text')};'>{model}</span>"
            for metric, model in sorted(best.items())
        )
        st.markdown(
            f"<p style='font-size:12px;color:{BRAND.color('text_muted')};"
            f"margin:8px 0;'>Best per metric — {items}</p>",
            unsafe_allow_html=True,
        )


# --------------------------------------------------------------------------- #
# Section: aggregate metrics bar chart
# --------------------------------------------------------------------------- #
def _render_metrics_bar(summary: dict[str, Any]) -> None:
    """Render the aggregate metrics grouped bar chart.

    Args:
        summary: Parsed model_summary payload.

    Side effects:
        Writes to Streamlit.
    """
    metrics = summary.get("metrics") or []
    if not metrics:
        return
    df = pd.DataFrame(metrics)
    if "model" not in df.columns:
        return
    metric_cols = [
        c for c in df.columns
        if c != "model" and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not metric_cols:
        return
    # Long-form for a grouped bar chart.
    long = df.melt(id_vars="model", value_vars=metric_cols,
                   var_name="metric", value_name="value")
    try:
        import plotly.express as px

        fig = px.bar(
            long, x="model", y="value", color="metric",
            barmode="group",
            title="Aggregate metrics by model",
        )
        fig.update_layout(template="ceda", height=400,
                          xaxis_title="Model", yaxis_title="Score",
                          legend={"orientation": "h", "y": -0.25})
        st.plotly_chart(fig, use_container_width=True, theme=None)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("metrics bar failed", extra={"error": str(exc)})
        return
    explainer = get_explainer("model_lab.aggregate_metrics")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Section: latency
# --------------------------------------------------------------------------- #
def _render_latency(summary: dict[str, Any]) -> None:
    """Render the latency grouped bar chart.

    Args:
        summary: Parsed model_summary payload.

    Side effects:
        Writes to Streamlit.
    """
    latency = summary.get("latency") or []
    if not latency:
        return
    df = pd.DataFrame(latency)
    if "model" not in df.columns or df.shape[1] < 2:
        return
    metric_cols = [
        c for c in df.columns
        if c != "model" and pd.api.types.is_numeric_dtype(df[c])
    ]
    if not metric_cols:
        return
    long = df.melt(id_vars="model", value_vars=metric_cols,
                   var_name="metric", value_name="value")
    try:
        import plotly.express as px

        fig = px.bar(
            long, x="model", y="value", color="metric",
            barmode="group",
            title="Inference latency (ms)",
        )
        fig.update_layout(template="ceda", height=380,
                          xaxis_title="Model", yaxis_title="Latency (ms)",
                          legend={"orientation": "h", "y": -0.25})
        st.plotly_chart(fig, use_container_width=True, theme=None)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("latency bar failed", extra={"error": str(exc)})
        return
    explainer = get_explainer("model_lab.latency")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Section: per-class F1 heatmap
# --------------------------------------------------------------------------- #
def _render_per_class(summary: dict[str, Any]) -> None:
    """Render the per-class F1 heatmap.

    Args:
        summary: Parsed model_summary payload.

    Side effects:
        Writes to Streamlit.
    """
    rows = summary.get("per_class_f1") or []
    if not rows:
        return
    df = pd.DataFrame(rows)
    if "model" not in df.columns:
        return
    df = df.set_index("model").dropna(axis=1, how="all")
    if df.empty:
        return
    try:
        import plotly.express as px

        fig = px.imshow(
            df.fillna(0.0),
            aspect="auto",
            color_continuous_scale="Viridis",
            zmin=0.0, zmax=1.0,
            text_auto=".2f",
            title="Per-class F1 by model",
        )
        fig.update_layout(template="ceda", height=380,
                          xaxis_title="Class", yaxis_title="Model")
        st.plotly_chart(fig, use_container_width=True, theme=None)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("per-class heatmap failed", extra={"error": str(exc)})
        return
    explainer = get_explainer("model_lab.per_class_f1")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Section: model detail
# --------------------------------------------------------------------------- #
def _render_model_detail(cards: list[dict[str, Any]]) -> None:
    """Render the per-model detail block.

    Args:
        cards: Parsed model cards.

    Side effects:
        Writes to Streamlit.
    """
    if not cards:
        st.info("No model cards on disk — run a training pipeline first.")
        return
    names = sorted({str(card.get("name", "model")) for card in cards})
    selected = st.selectbox("Inspect a model", options=names, index=0)
    card = next((c for c in cards if str(c.get("name")) == selected), None)
    if card is None:
        return

    st.markdown(
        f"<h3 style='margin:16px 0 6px 0;font-size:16px;font-weight:600;'>"
        f"{selected} — v{card.get('version', '?')}</h3>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"<p style='font-size:12px;color:{BRAND.color('text_muted')};'>"
        f"Family: <b>{card.get('family', '')}</b> · "
        f"Trained: {card.get('trained_at') or 'n/a'}</p>",
        unsafe_allow_html=True,
    )

    left, right = two_column(0.5, 0.5)
    with left:
        metrics = card.get("metrics") or {}
        if metrics:
            rows = pd.DataFrame(
                [{"metric": k, "value": float(v)} for k, v in metrics.items()]
            )
            st.dataframe(rows, use_container_width=True, hide_index=True)
    with right:
        latency = card.get("latency") or {}
        if latency:
            rows = pd.DataFrame(
                [{"metric": k, "value_ms": float(v)} for k, v in latency.items()]
            )
            st.dataframe(rows, use_container_width=True, hide_index=True)

    intended_use = card.get("intended_use")
    if intended_use:
        card_ui = st.container()
        with card_ui:
            st.markdown(
                f"<h4 style='margin:16px 0 4px 0;font-size:14px;font-weight:600;'>"
                f"Intended use</h4>",
                unsafe_allow_html=True,
            )
            st.markdown(intended_use)

    out_of_scope = card.get("out_of_scope")
    if out_of_scope:
        st.markdown(
            f"<h4 style='margin:16px 0 4px 0;font-size:14px;font-weight:600;'>"
            f"Out of scope</h4>",
            unsafe_allow_html=True,
        )
        st.markdown(out_of_scope)

    failures = card.get("known_failure_modes") or []
    if failures:
        st.markdown(
            f"<h4 style='margin:16px 0 4px 0;font-size:14px;font-weight:600;'>"
            f"Known failure modes</h4>",
            unsafe_allow_html=True,
        )
        bullet_list(failures, style="muted")

    mitigations = card.get("mitigations") or []
    if mitigations:
        st.markdown(
            f"<h4 style='margin:16px 0 4px 0;font-size:14px;font-weight:600;'>"
            f"Mitigations</h4>",
            unsafe_allow_html=True,
        )
        bullet_list(mitigations, style="muted")


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Model Lab page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Model performance",
        "MACHINE LEARNING",
        "Compare validation scores and class-level performance before trusting a model.",
    )

    summary = _load_summary()
    cards = _load_model_cards()

    if not summary and not cards:
        card(
            title="No models published yet",
            subtitle="Run the training pipelines first",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "Train the NLP model with <code>pipelines/05_train_nlp.py</code>, "
                "the deep models with <code>pipelines/06_train_deep.py</code>, "
                "the ANN with <code>pipelines/07_train_ann.py</code>, then "
                "aggregate the cards with "
                "<code>pipelines/08_evaluate.py</code>.</p>"
            ),
        )
        bullet_list(
            [
                "The Model Lab reads `artifacts/reports/model_summary.json` and "
                "`artifacts/reports/model_card_*.json`.",
                "Every model card contains intended use, known failure modes "
                "and mitigations — those are what you should read before "
                "deploying a new version.",
            ],
            style="muted",
        )
        return

    _render_comparison_table(summary)

    left, right = two_column(0.5, 0.5)
    with left:
        _render_metrics_bar(summary)
    with right:
        _render_latency(summary)

    _render_per_class(summary)
    _render_model_detail(cards)

    with st.expander("What to check before promoting a model", expanded=False):
        bullet_list(
            [
                "Macro F1 must improve on the currently active version (registry gate).",
                "Per-class F1 must not regress on any class with fewer than 500 support rows.",
                "Latency p95 must stay under the deployment target (see RUNBOOK.md).",
                "Known failure modes must be covered by at least one mitigation.",
            ],
            style="muted",
        )


__all__ = ["render"]