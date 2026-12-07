# FILE: dashboard/pages/04_Correlation_Selection.py
"""Correlation & Feature Selection page.

Renders the multivariate correlation figures plus the mutual-information
and recursive-feature-elimination rankings that drive the final feature
set.

Sections:

1. **Correlation heatmap + dendrogram** — read from
   ``artifacts/figures/gallery.json`` (as produced by
   ``pipelines/03_eda.py``).
2. **Mutual information** — the top-``k`` features by MI score against
   the canonical label, rendered as a horizontal bar chart and
   accompanied by an inline explainer.
3. **RFE curve** — macro-F1 vs ``k`` from
   ``artifacts/features/rfe_meta.json``, with a line chart and a
   summary of the best ``k``.
4. **Frozen feature set** — the ``artifacts/features/selected.json``
   file, with the redundancy pairs that the Spearman guard rejected.

The page never raises on missing inputs — each section renders a
placeholder card with a pointer to the pipeline that produces the input.

Synopsis objective served: §4.13 page 04 (Correlation & Feature
Selection) + §4.4 (MI, RFE, selection).

Side effects: reads from ``artifacts/``; writes to Streamlit.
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
from dashboard.components.eda_gallery import render_gallery_figure
from dashboard.components.plotly_helpers import bar_chart, line_chart
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.correlation")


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


def _load_gallery() -> dict[str, Any]:
    """Return the parsed gallery payload.

    Returns:
        Parsed payload or ``{}``.
    """
    try:
        from src.eda.gallery import load_gallery

        return load_gallery()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("gallery unavailable", extra={"error": str(exc)})
        return {}


def _load_mi() -> pd.DataFrame | None:
    """Return the mutual-information ranking as a DataFrame.

    Returns:
        DataFrame with ``feature`` and ``mutual_info`` columns, or
        ``None`` if the file is missing.
    """
    from config.paths import PATHS

    path = PATHS.artifacts_features / "mutual_info.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return None
    if not {"feature", "mutual_info"}.issubset(df.columns):
        return None
    return df.sort_values("mutual_info", ascending=False).reset_index(drop=True)


def _load_rfe_meta() -> dict[str, Any]:
    """Return the RFE metadata payload.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    return _read_json(PATHS.artifacts_features / "rfe_meta.json")


def _load_selection_report() -> dict[str, Any]:
    """Return the selection report.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    return _read_json(PATHS.artifacts_features / "selection_report.json")


def _load_selected() -> dict[str, Any]:
    """Return the frozen feature set payload.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    return _read_json(PATHS.artifacts_features / "selected.json")


# --------------------------------------------------------------------------- #
# Sections
# --------------------------------------------------------------------------- #
def _section_heatmap(gallery: dict[str, Any]) -> None:
    """Render the correlation heatmap and dendrogram from the gallery.

    Args:
        gallery: Parsed gallery payload.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:20px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Correlation structure</h3>",
        unsafe_allow_html=True,
    )
    entries = [
        e for e in gallery.get("figures", []) or []
        if str(e.get("explainer_key", "")).startswith("multivariate.")
    ]
    if not entries:
        st.info(
            "No correlation figures found — run `pipelines/03_eda.py` to "
            "generate them."
        )
        return
    for entry in entries:
        render_gallery_figure(entry, key_prefix="feature-analysis")


def _section_mi(mi_df: pd.DataFrame | None) -> None:
    """Render the mutual-information bar chart.

    Args:
        mi_df: MI ranking DataFrame or ``None``.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Mutual information ranking</h3>",
        unsafe_allow_html=True,
    )
    if mi_df is None or mi_df.empty:
        st.info(
            "Mutual information is not available — run "
            "`pipelines/04_features.py` to compute it."
        )
        return
    top = mi_df.head(25).copy()
    top["feature"] = top["feature"].astype(str)
    records = top.to_dict("records")
    fig = bar_chart(
        records,
        x="feature",
        y="mutual_info",
        title="Top-25 features by mutual information vs canonical label",
        colour=BRAND.color("primary"),
        horizontal=True,
        height=520,
    )
    chart_with_explainer(
        fig,
        explainer_key="correlation.mutual_info",
        caption="Mutual information measures how much each feature reduces "
                "uncertainty about the label. Higher is better.",
    )


def _section_rfe(rfe_meta: dict[str, Any]) -> None:
    """Render the RFE curve and summary.

    Args:
        rfe_meta: Parsed RFE metadata.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Recursive Feature Elimination</h3>",
        unsafe_allow_html=True,
    )
    curve = rfe_meta.get("curve") if isinstance(rfe_meta, dict) else None
    if not curve:
        st.info(
            "RFE curve not available — run `pipelines/04_features.py` first."
        )
        return
    fig = line_chart(
        curve,
        x="k",
        y="macro_f1",
        title="RFE — validation macro-F1 by k",
        height=340,
    )
    chart_with_explainer(
        fig,
        explainer_key="correlation.rfe_curve",
        caption="RFE walks a Random Forest down to k ∈ {10, 20, 40}. The best "
                "k is the smallest number of features that maximises "
                "cross-validated macro-F1.",
    )
    left, right = two_column(0.5, 0.5)
    with left:
        st.metric(
            "Best k",
            f"{int(rfe_meta.get('best_k', 0) or 0)}",
            f"n_features = {len(rfe_meta.get('best_features', []) or [])}",
        )
    with right:
        st.metric(
            "Samples used",
            f"{int(rfe_meta.get('n_samples', 0) or 0):,}",
            f"elapsed {float(rfe_meta.get('elapsed_seconds', 0) or 0):.1f}s",
        )


def _section_selection(selection_report: dict[str, Any],
                       selected: dict[str, Any]) -> None:
    """Render the frozen feature set and the Spearman guard decisions.

    Args:
        selection_report: Parsed selection report.
        selected: Parsed selected-features payload.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Frozen feature set</h3>",
        unsafe_allow_html=True,
    )
    features = selected.get("selected") if isinstance(selected, dict) else None
    if not features:
        st.info(
            "Selected feature set is not available — run "
            "`pipelines/04_features.py` to freeze it."
        )
        return
    dropped = selection_report.get("dropped_redundant") or []
    threshold = float(selection_report.get("spearman_threshold", 0.95) or 0.95)

    st.markdown(
        f"<p style='font-size:13px;color:{BRAND.color('text')};'>"
        f"<strong>{len(features)}</strong> features kept after the Spearman "
        f"|ρ| &gt; {threshold:.2f} redundancy guard.</p>",
        unsafe_allow_html=True,
    )
    st.code("\n".join(str(f) for f in features), language="text")

    if dropped:
        with st.expander(f"Dropped redundant pairs ({len(dropped)})", expanded=False):
            df = pd.DataFrame(dropped)
            keep = [c for c in ("feature_a", "feature_b", "spearman", "dropped") if c in df.columns]
            st.dataframe(df[keep], use_container_width=True, hide_index=True)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Correlation & Feature Selection page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Feature analysis",
        "FEATURE ENGINEERING",
        "Review feature redundancy, predictive value, and the final selected set.",
    )

    gallery = _load_gallery()
    mi_df = _load_mi()
    rfe_meta = _load_rfe_meta()
    selection_report = _load_selection_report()
    selected = _load_selected()

    _section_heatmap(gallery)
    _section_mi(mi_df)
    _section_rfe(rfe_meta)
    _section_selection(selection_report, selected)

    with st.expander("How to interpret this page", expanded=False):
        bullet_list(
            [
                "Highly correlated features (|ρ| > 0.95) are pruned to keep the model stable and the explanations interpretable.",
                "MI scores rank features individually; RFE measures them jointly, so a feature with low MI can still be valuable if it is complementary.",
                "The frozen set is used by every downstream model — changing it invalidates previous model artifacts.",
            ],
            style="muted",
        )


__all__ = ["render"]