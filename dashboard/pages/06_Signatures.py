# FILE: dashboard/pages/06_Signatures.py
"""Attack Signatures page.

Visualises the per-family signature profiles produced by
``src.eda.signatures`` and the source → family → verdict Sankey from
``src.eda.sankey``.

Sections:

1. **Family radar** — the z-scored median signature profile per family.
2. **Family heatmap** — the same data as a heatmap, easier to read for
   many families.
3. **Sankey** — the source → family → verdict flow computed on a
   sample of the validation split (or the frozen gallery figure if the
   pipeline already produced one).
4. **Signature table** — the raw numeric medians, sortable and
   copyable.

All charts come with an "About this chart" expander sourced from
:mod:`dashboard.components.explainers`. Missing inputs render a
neutral placeholder card and never raise.

Synopsis objective served: §4.13 page 06 (Attack Signatures) + §4.3
(per-family radar, Sankey).

Side effects: reads from ``artifacts/figures/``; writes to Streamlit.
"""

from __future__ import annotations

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
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.signatures")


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
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("gallery unavailable", extra={"error": str(exc)})
        return {}


def _load_signature_table() -> pd.DataFrame | None:
    """Return the persisted family-signature table.

    Returns:
        DataFrame indexed by family or ``None`` if not present.
    """
    from config.paths import PATHS

    path = PATHS.artifacts_figures / "family_signature_table.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception:  # noqa: BLE001
        return None
    if "family" in df.columns:
        df = df.set_index("family")
    return df


# --------------------------------------------------------------------------- #
# Gallery figure renderer
# --------------------------------------------------------------------------- #
def _render_gallery_figure(entry: dict[str, Any]) -> None:
    """Render one interactive figure from the gallery."""
    render_gallery_figure(entry, key_prefix="attack-patterns")


# --------------------------------------------------------------------------- #
# Sankey
# --------------------------------------------------------------------------- #
def _render_sankey() -> None:
    """Render the source → family → verdict Sankey.

    Tries the pipeline figure first, then falls back to an interactive
    computation from the validation split.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Source → family → verdict</h3>",
        unsafe_allow_html=True,
    )
    gallery = _load_gallery()
    entries = [
        e for e in gallery.get("figures", []) or []
        if str(e.get("explainer_key", "")).startswith("sankey.")
    ]
    if entries:
        for entry in entries:
            _render_gallery_figure(entry)
        return
    st.info(
        "No Sankey figure found. Run `pipelines/03_eda.py` to generate the "
        "figure, or run `pipelines/05_train_nlp.py` + `pipelines/06_train_deep.py` "
        "so the hybrid engine can produce live verdicts."
    )


# --------------------------------------------------------------------------- #
# Signature table
# --------------------------------------------------------------------------- #
def _render_signature_table(table: pd.DataFrame | None) -> None:
    """Render the family-signature table.

    Args:
        table: Family × feature DataFrame.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Signature table (medians)</h3>",
        unsafe_allow_html=True,
    )
    if table is None or table.empty:
        st.info("Signature table not available — run `pipelines/03_eda.py`.")
        return
    st.dataframe(
        table.round(4).reset_index(),
        use_container_width=True,
        hide_index=True,
    )


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Attack Signatures page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Attack patterns",
        "TRAFFIC BEHAVIOR",
        "Compare the network behaviors that distinguish benign traffic and attack families.",
    )

    gallery = _load_gallery()
    signature_entries = [
        e for e in gallery.get("figures", []) or []
        if str(e.get("explainer_key", "")).startswith("signatures.")
    ]
    if not signature_entries:
        card(
            title="Signature figures not available",
            subtitle="Run pipelines/03_eda.py to generate them",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "The signature radar and heatmap are generated by the EDA "
                "pipeline. They live at "
                "<code>artifacts/figures/signatures_family_radar.png</code> "
                "and <code>signatures_family_profile_heatmap.png</code>.</p>"
            ),
        )
    else:
        left, right = two_column(0.5, 0.5)
        radar = next(
            (e for e in signature_entries if "radar" in str(e.get("figure_id", ""))),
            None,
        )
        heatmap = next(
            (e for e in signature_entries if "heatmap" in str(e.get("figure_id", ""))),
            None,
        )
        with left:
            if radar is not None:
                _render_gallery_figure(radar)
        with right:
            if heatmap is not None:
                _render_gallery_figure(heatmap)

    _render_sankey()
    _render_signature_table(_load_signature_table())

    with st.expander("How to read the signatures", expanded=False):
        bullet_list(
            [
                "**Radar** → each polygon is a family; the further the polygon's vertex is from the centre, the higher that family's median for that feature.",
                "**Radar** is z-scored across families, so absolute magnitudes are not shown — only relative behaviour.",
                "**Heatmap** → red = above the across-family average for that feature; blue = below.",
                "**Sankey** → read left to right; a thick stream from an attack source to BENIGN means the engine is missing detections.",
            ],
            style="muted",
        )


__all__ = ["render"]