# FILE: dashboard/pages/02_Ingest_Quality.py
"""Ingest & Data Quality page.

Renders:

* the manifest table (file → scenarios → rows → sha256) with copyable
  hashes;
* the ingest audit table (per-file, per-family sample rows);
* a KPI row summarising rejections, duplicates removed and dedupe pass;
* two charts: sampled rows per file and per-family distribution with an
  "About this chart" expander each;
* a cleaning-report panel that surfaces dropped columns, inf replaced,
  NaN imputed and outlier flag counts from
  ``artifacts/reports/cleaning_report.json``.

Missing artifacts render a neutral placeholder card with a pointer to
the pipeline that produces them; the page never raises.

Synopsis objective served: §4.13 page 02 (Ingest & Data Quality) +
§4.2 cleaning report visibility + user requirement "explain each chart".

Side effects: reads from ``data/samples`` and ``artifacts/reports``;
writes to Streamlit.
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
from dashboard.components.plotly_helpers import (
    bar_chart,
    family_colour_map,
    pie_chart,
)
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.ingest")


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _load_manifest() -> dict[str, Any]:
    """Return the parsed sample manifest.

    Returns:
        Parsed payload or ``{}``.
    """
    try:
        from src.ingest.manifest import load_manifest

        return load_manifest()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("manifest unavailable", extra={"error": str(exc)})
        return {}


def _load_audit() -> dict[str, Any]:
    """Return the parsed ingest-audit JSON.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    path = PATHS.artifacts / "ingest_audit.json"
    if not path.exists():
        return {}
    try:
        from src.utils.io import read_json

        return read_json(path)
    except Exception:  # noqa: BLE001
        return {}


def _load_cleaning_report() -> dict[str, Any]:
    """Return the parsed cleaning report.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    path = PATHS.artifacts_reports / "cleaning_report.json"
    if not path.exists():
        return {}
    try:
        from src.utils.io import read_json

        return read_json(path)
    except Exception:  # noqa: BLE001
        return {}


def _load_feature_registry() -> dict[str, Any]:
    """Return the active feature-set payload.

    Returns:
        Parsed payload or ``{}``.
    """
    from config.paths import PATHS

    path = PATHS.artifacts_features / "active.json"
    if not path.exists():
        return {}
    try:
        from src.utils.io import read_json

        return read_json(path)
    except Exception:  # noqa: BLE001
        return {}


# --------------------------------------------------------------------------- #
# KPI
# --------------------------------------------------------------------------- #
def _kpi_row(manifest: dict[str, Any],
             audit: dict[str, Any],
             cleaning: dict[str, Any]) -> None:
    """Render the KPI row for the page.

    Args:
        manifest: Parsed manifest.
        audit: Parsed audit.
        cleaning: Parsed cleaning report.

    Side effects:
        Writes to Streamlit.
    """
    totals = manifest.get("totals") or {}
    files = manifest.get("files") or []
    rows_removed = int(cleaning.get("rows_subsampled_dropped", 0) or 0)
    inf_count = int(sum((cleaning.get("inf_replaced") or {}).values()))
    nan_count = int(sum((cleaning.get("nan_counts_before") or {}).values()))
    outlier_report = cleaning.get("outlier_report") or {}
    iqr_flag = int(outlier_report.get("n_flagged_iqr", 0) or 0)

    cols = st.columns(4)
    kpis = [
        ("Files", f"{len(files)}", "all ten raw CSVs ingested"),
        ("Rows (raw → sampled)",
         f"{int(totals.get('rows_total', 0)):,} → {int(totals.get('rows_kept', 0)):,}",
         f"rejected {int(totals.get('rows_rejected', 0)):,}"),
        ("Cleaning drops", f"{rows_removed:,}", "by per-class cap"),
        ("Outlier flags", f"{iqr_flag:,}", f"{inf_count:,} inf → NaN, {nan_count:,} NaN imputed"),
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
# Manifest table
# --------------------------------------------------------------------------- #
def _manifest_table(manifest: dict[str, Any]) -> pd.DataFrame | None:
    """Return the manifest as a tidy DataFrame.

    Args:
        manifest: Parsed manifest.

    Returns:
        DataFrame or ``None`` if the manifest is empty.
    """
    rows = manifest.get("files") or []
    if not rows:
        return None
    records: list[dict[str, Any]] = []
    for entry in rows:
        if not isinstance(entry, dict):
            continue
        records.append(
            {
                "file": entry.get("basename", ""),
                "scenarios": entry.get("scenarios", ""),
                "rows_total": int(entry.get("rows_total", 0)),
                "rows_kept": int(entry.get("rows_kept", 0)),
                "rows_rejected": int(entry.get("rows_rejected", 0)),
                "sha256 (first 12)": str(entry.get("sha256", ""))[:12],
            }
        )
    return pd.DataFrame(records)


def _audit_table(audit: dict[str, Any]) -> pd.DataFrame | None:
    """Return the ingest audit as a tidy DataFrame.

    Args:
        audit: Parsed audit.

    Returns:
        DataFrame or ``None``.
    """
    rows = audit.get("rows") or []
    if not rows:
        return None
    records = [
        {
            "file": r.get("file", ""),
            "family": r.get("family", ""),
            "rows_in_sample": int(r.get("rows_in_sample", 0)),
            "share_of_file": float(r.get("share_of_file", 0.0)),
        }
        for r in rows
        if isinstance(r, dict)
    ]
    return pd.DataFrame(records)


# --------------------------------------------------------------------------- #
# Charts
# --------------------------------------------------------------------------- #
def _rows_per_file_chart(manifest: dict[str, Any]) -> None:
    """Render the sampled-rows-per-file bar chart.

    Args:
        manifest: Parsed manifest.

    Side effects:
        Writes to Streamlit.
    """
    rows = manifest.get("files") or []
    records = [
        {"file": str(r.get("basename", "")), "sampled": int(r.get("rows_kept", 0))}
        for r in rows if isinstance(r, dict)
    ]
    if not records:
        st.info("Manifest is empty — run `pipelines/01_ingest.py` first.")
        return
    fig = bar_chart(
        records,
        x="file",
        y="sampled",
        title="Sampled rows per raw file",
        colour=BRAND.color("primary"),
        show_values=True,
        height=340,
    )
    chart_with_explainer(
        fig,
        explainer_key="overview.rows_per_file",
        caption="Total sampled rows kept from each of the ten raw CSVs.",
    )


def _family_donut(manifest: dict[str, Any]) -> None:
    """Render the family-distribution donut.

    Args:
        manifest: Parsed manifest.

    Side effects:
        Writes to Streamlit.
    """
    totals: dict[str, int] = {}
    for entry in manifest.get("files", []) or []:
        if not isinstance(entry, dict):
            continue
        for family, count in (entry.get("family_counts") or {}).items():
            try:
                totals[str(family)] = totals.get(str(family), 0) + int(count)
            except (TypeError, ValueError):
                continue
    if not totals:
        st.info("No per-family counts available yet.")
        return
    fig = pie_chart(
        [{"family": f, "count": c} for f, c in totals.items()],
        values="count",
        names="family",
        title="Sampled rows per family",
        colour_map=family_colour_map(),
        height=340,
    )
    chart_with_explainer(
        fig,
        explainer_key="overview.family_donut",
        caption="Aggregated per-family counts across the ten files.",
    )


# --------------------------------------------------------------------------- #
# Cleaning report
# --------------------------------------------------------------------------- #
def _cleaning_panel(cleaning: dict[str, Any]) -> None:
    """Render the cleaning-report summary as a card.

    Args:
        cleaning: Parsed cleaning report.

    Side effects:
        Writes to Streamlit.
    """
    if not cleaning:
        card(
            title="Cleaning report",
            subtitle="Not yet generated",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "Run `pipelines/02_clean.py` to produce "
                "`artifacts/reports/cleaning_report.json`.</p>"
            ),
        )
        return

    dropped = cleaning.get("dropped_columns") or []
    dropped_constant = cleaning.get("dropped_constant_columns") or []
    inf_replaced = cleaning.get("inf_replaced") or {}
    outlier = cleaning.get("outlier_report") or {}
    rows_in = int(cleaning.get("rows_in", 0))
    rows_out = int(cleaning.get("rows_out", 0))
    rows_dropped = int(cleaning.get("rows_subsampled_dropped", 0))
    feature_cols = cleaning.get("feature_columns") or []

    body_rows = [
        ("Rows in → out", f"{rows_in:,} → {rows_out:,}"),
        ("Rows dropped by cap", f"{rows_dropped:,}"),
        ("Features retained", f"{len(feature_cols)}"),
        ("Non-feature cols dropped", f"{len(dropped)}"),
        ("Constant cols dropped", f"{len(dropped_constant)}"),
        ("±Inf features cleaned", f"{len(inf_replaced)}"),
        ("IQR-flagged rows", f"{int(outlier.get('n_flagged_iqr', 0)):,}"),
        ("Isolation-Forest-flagged rows", f"{int(outlier.get('n_flagged_iforest', 0)):,}"),
    ]
    rows_html = "".join(
        f"<div style='display:flex;justify-content:space-between;"
        f"padding:4px 0;border-bottom:1px solid {BRAND.color('grid')};'>"
        f"<span style='font-size:12px;color:{BRAND.color('text_muted')};'>{k}</span>"
        f"<span style='font-size:12px;font-family:JetBrains Mono,monospace;"
        f"color:{BRAND.color('text')};'>{v}</span></div>"
        for k, v in body_rows
    )
    card(
        title="Cleaning report",
        subtitle="Every transform applied by pipelines/02_clean.py",
        body_markdown=rows_html,
    )


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Ingest & Data Quality page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "Data quality",
        "DATA PREPARATION",
        "Review source coverage, sampling, cleaning, and the features used by the models.",
    )

    manifest = _load_manifest()
    audit = _load_audit()
    cleaning = _load_cleaning_report()
    features = _load_feature_registry()

    _kpi_row(manifest, audit, cleaning)

    # Manifest table.
    with st.expander("Manifest — file → scenarios → rows → sha256", expanded=True):
        df = _manifest_table(manifest)
        if df is not None and not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Manifest not available — run `pipelines/01_ingest.py`.")

    # Audit table.
    with st.expander("Ingest audit — per (file, family) sampled rows", expanded=False):
        df = _audit_table(audit)
        if df is not None and not df.empty:
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("Audit not available — run `pipelines/01_ingest.py`.")

    # Charts.
    left, right = two_column(0.5, 0.5)
    with left:
        _rows_per_file_chart(manifest)
    with right:
        _family_donut(manifest)

    # Cleaning panel + feature-set summary.
    left, right = two_column(0.55, 0.45)
    with left:
        _cleaning_panel(cleaning)
    with right:
        active = features.get("active") if isinstance(features, dict) else None
        if active:
            card(
                title="Feature set",
                subtitle="Frozen by pipelines/04_features.py",
                body_markdown=(
                    f"<p style='font-size:13px;color:{BRAND.color('text')};'>"
                    f"Active version: <span style='font-family:JetBrains Mono,"
                    f"monospace;color:{BRAND.color('primary')};'>"
                    f"v{active}</span></p>"
                    "<p style='font-size:12px;color:"
                    f"{BRAND.color('text_muted')};'>"
                    "The frozen feature list is the single source of truth "
                    "for the NLP, deep and ANN models. Downstream pipelines "
                    "read it through `src.features.registry.load_active_features()`."
                    "</p>"
                ),
            )
        else:
            card(
                title="Feature set",
                subtitle="Not yet published",
                body_markdown=(
                    f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                    "Run `pipelines/04_features.py` to freeze a feature set."
                    "</p>"
                ),
            )

    # Suggestions.
    with st.expander("What to do next", expanded=False):
        bullet_list(
            [
                "If any file's `rows_rejected` is unexpectedly high, inspect `artifacts/ingest_rejects.parquet`.",
                "If `dropped_constant_columns` is large, a feature has collapsed after scaling — check the cleaning report.",
                "If `IQR-flagged rows` ≈ 0, the dataset may already be very clean; consider whether the source was pre-filtered.",
                "If the manifest SHA-256 changes between runs, a raw file changed on disk — re-run all pipelines end-to-end.",
            ],
            style="muted",
        )


__all__ = ["render"]