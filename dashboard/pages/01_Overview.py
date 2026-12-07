# FILE: dashboard/pages/01_Overview.py
"""Overview page of the CybersecurityEDA dashboard.

Landing page after the sidebar. Renders:

* a top KPI row: total flows, number of files ingested, number of
  attack families present, number of model cards;
* a project summary card with links to the other pages;
* a "system status" card listing model availability from
  ``/health`` (if the API is reachable) or from local artifacts
  otherwise;
* true family counts from the full validation split;
* classifier validation accuracy and macro-F1 from the evaluation report.

Missing inputs render neutral placeholder panels rather than raising.

Synopsis objective served: §4.13 page 01.

Side effects: reads from ``artifacts/`` and ``data/processed/``; writes
to Streamlit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.paths import PATHS
from dashboard.components.card import (
    bullet_list,
    card,
    page_header,
    section,
    two_column,
)
from dashboard.components.plotly_helpers import bar_chart, family_colour_map
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.overview")


# --------------------------------------------------------------------------- #
# Data helpers
# --------------------------------------------------------------------------- #
def _safe_read_json(path: Path) -> dict[str, Any]:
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


def _safe_read_parquet(path: Path,
                       columns: list[str] | None = None) -> pd.DataFrame | None:
    """Read selected Parquet columns or return ``None`` if unavailable.

    Args:
        path: Absolute path.

    Returns:
        DataFrame or ``None``.
    """
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading parquet", extra={"path": str(path), "error": str(exc)})
        return None


# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
def _kpi_row(manifest: dict[str, Any],
             model_cards: list[dict[str, Any]]) -> None:
    """Render the four KPI tiles at the top of the page.

    Args:
        manifest: Sample manifest payload.
        model_cards: List of parsed model-card payloads.

    Side effects:
        Writes to Streamlit.
    """
    files = manifest.get("files") or []
    totals = manifest.get("totals") or {}
    families: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            continue
        for family in (entry.get("family_counts") or {}).keys():
            families.add(str(family))

    cols = st.columns(4)
    kpis = [
        ("Total flows", f"{int(totals.get('rows_total', 0)):,}",
         f"{len(files)} files ingested"),
        ("Sampled rows", f"{int(totals.get('rows_kept', 0)):,}",
         f"rejected {int(totals.get('rows_rejected', 0)):,}"),
        ("Attack families", f"{len(families)}",
         "benign + 7 attack families"),
        ("Model cards", f"{len(model_cards)}",
         "NLP, deep, ANN"),
    ]
    for col, (label, value, delta) in zip(cols, kpis):
        with col:
            st.markdown(
                f"<div class='ceda-kpi'><div class='label'>{label}</div>"
                f"<div class='value'>{value}</div>"
                f"<div class='delta'>{delta}</div></div>",
                unsafe_allow_html=True,
            )


# --------------------------------------------------------------------------- #
# Model availability
# --------------------------------------------------------------------------- #
def _model_availability() -> dict[str, str]:
    """Return the active version of every model.

    Returns:
        Mapping ``family/name -> active_version``.
    """
    out: dict[str, str] = {}
    try:
        from src.registry.model_store import ModelStore

        store = ModelStore()
        for family, name in (
            ("nlp", "flowlang_linear"),
            ("deep", "cnn_lstm"),
            ("deep", "autoencoder"),
            ("ann", "sklearn"),
            ("ann", "keras"),
        ):
            version = store.active_version(family, name)
            if version:
                out[f"{family}/{name}"] = version
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading registry", extra={"error": str(exc)})
    return out


# --------------------------------------------------------------------------- #
# Results charts
# --------------------------------------------------------------------------- #
def _render_family_distribution(frame: pd.DataFrame | None) -> None:
    """Render the true family counts from the full validation split."""
    if frame is None or "family" not in frame:
        st.info("Validation labels are not available.")
        return
    counts = frame["family"].astype(str).value_counts().sort_values()
    display_names = {
        name: name.replace("_", " ").title()
        for name in counts.index
    }
    colour_map = family_colour_map()
    chart_colours = {
        display_names[name]: colour_map.get(name, BRAND.color("primary"))
        for name in counts.index
    }
    records = [
        {"family": display_names[name], "count": int(count)}
        for name, count in counts.items()
    ]
    fig = bar_chart(
        records,
        x="count",
        y="family",
        horizontal=True,
        colour_map=chart_colours,
        show_values=True,
        height=max(320, 38 * len(records) + 96),
    )
    fig.update_layout(
        title="",
        xaxis_title="Flows",
        yaxis_title="",
        margin={"l": 120, "r": 34, "t": 18, "b": 48},
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Ground-truth family counts across the complete validation split.")


def _render_model_scores(summary: dict[str, Any]) -> None:
    """Render accuracy and macro-F1 from the saved model evaluation."""
    rows = summary.get("metrics") or []
    model_names = {
        "flowlang_linear": "FlowLang",
        "cnn_lstm": "CNN-LSTM",
        "keras": "ANN · Keras",
        "sklearn": "ANN · sklearn",
    }
    models: list[tuple[str, dict[str, Any]]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("model") not in model_names:
            continue
        if pd.notna(row.get("accuracy")) or pd.notna(row.get("macro_f1")):
            models.append((model_names[row["model"]], row))
    if not models:
        st.info("Model evaluation results are not available.")
        return

    fig = go.Figure()
    for metric, label, colour in (
        ("accuracy", "Accuracy", BRAND.color("primary")),
        ("macro_f1", "Macro F1", BRAND.color("positive")),
    ):
        fig.add_bar(
            name=label,
            x=[name for name, row in models if pd.notna(row.get(metric))],
            y=[float(row[metric]) for _, row in models if pd.notna(row.get(metric))],
            marker_color=colour,
            hovertemplate="%{x}<br>" + label + ": %{y:.1%}<extra></extra>",
        )
    fig.update_layout(
        template="ceda",
        title="",
        barmode="group",
        height=360,
        xaxis_title="",
        yaxis_title="Score",
        yaxis={"range": [0, 1], "tickformat": ".0%"},
        legend={"orientation": "h", "y": 1.12, "x": 1, "xanchor": "right"},
        margin={"l": 52, "r": 24, "t": 34, "b": 72},
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)
    st.caption("Macro F1 weights every class equally; accuracy can hide missed attack classes.")


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Overview page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Overview",
        "CYBERSECURITY ANALYTICS",
        "Explore the data, understand model performance, and test predictions.",
    )

    manifest = _safe_read_json(PATHS.sample_manifest)
    model_cards = []
    reports_dir = PATHS.artifacts_reports
    if reports_dir.exists():
        from src.utils.io import read_json

        for path in sorted(reports_dir.glob("model_card_*.json")):
            try:
                payload = read_json(path)
                if isinstance(payload, dict):
                    model_cards.append(payload)
            except Exception:  # noqa: BLE001
                continue

    val_frame = _safe_read_parquet(
        PATHS.data_processed / "val.parquet",
        columns=["label", "family"],
    )
    model_summary = _safe_read_json(reports_dir / "model_summary.json")

    _kpi_row(manifest, model_cards)

    # Model availability + project summary.
    left, right = two_column(0.6, 0.4)
    with left:
        card(
            title="Project summary",
            subtitle="From raw network flows to evaluated detection models",
            body_markdown=(
                "<p style='font-size:13px;line-height:1.6;color:"
                f"{BRAND.color('text')};'>"
                "Explore traffic patterns, review class balance and compare "
                "machine-learning results. Then test a flow and inspect the "
                "features behind its prediction."
                "</p>"
            ),
        )
        bullet_list(
            [
                "**Data & EDA** — inspect quality, distributions and relationships.",
                "**Machine learning** — compare validation scores and class performance.",
                "**Detection** — test predictions or follow simulated traffic.",
            ],
            style="muted",
        )
    with right:
        availability = _model_availability()
        if availability:
            rows_html = "".join(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:6px 0;border-bottom:1px solid "
                f"{BRAND.color('grid')};'>"
                f"<span style='font-size:12px;color:{BRAND.color('text')};'>"
                f"{name}</span>"
                f"<span style='font-size:12px;font-family:JetBrains Mono,"
                f"monospace;color:{BRAND.color('primary')};'>v{version}</span>"
                f"</div>"
                for name, version in availability.items()
            )
            card(
                title="Active models",
                subtitle="Loaded from the versioned registry",
                body_markdown=rows_html,
            )
        else:
            card(
                title="Active models",
                subtitle="No models are active yet",
                body_markdown=(
                    f"<p style='font-size:13px;color:{BRAND.color('text_muted')};'>"
                    "Run `pipelines/05_train_nlp.py`, `06_train_deep.py` and "
                    "`07_train_ann.py` to publish models to the registry."
                    "</p>"
                ),
            )

    section(
        "Dataset and model results",
        "Ground-truth traffic distribution and validation scores from the trained classifiers.",
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("#### Validation traffic by family")
        _render_family_distribution(val_frame)
    with right:
        st.markdown("#### Classifier validation scores")
        _render_model_scores(model_summary)


__all__ = ["render"]