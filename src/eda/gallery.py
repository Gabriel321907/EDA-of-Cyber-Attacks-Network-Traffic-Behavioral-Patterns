# FILE: src/eda/gallery.py
"""Consolidated EDA gallery.

Runs every EDA module in the required order, writes a single
``artifacts/figures/gallery.json`` manifest plus ``gallery.md`` index, and
returns the combined list of :class:`src.eda.univariate.FigureRecord`.

The gallery is what the dashboard reads on startup to populate the
*Univariate/Bivariate*, *Correlation & Feature Selection*, *Dimensionality
Reduction*, *Attack Signatures*, and *Temporal* pages without re-running
any computation, and what the PDF report iterates over to embed every
figure with its explanation.

Explanation keys produced by sub-modules are resolved through
:mod:`dashboard.components.explainers`; the gallery itself does not
duplicate their content.

Synopsis objective served: §4.3 EDA (all figures, one place);
§4.13 dashboard pages 03/04/05/06; §9 "one-click PDF report".

Side effects: writes PNG + HTML + JSON for every figure, plus
``artifacts/figures/gallery.json`` and ``artifacts/figures/gallery.md``.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

import pandas as pd

from config.paths import PATHS, rel
from src.eda.bivariate import run_bivariate
from src.eda.multivariate import run_multivariate
from src.eda.sankey import run_sankey
from src.eda.signatures import run_signatures
from src.eda.temporal import run_temporal
from src.eda.univariate import FigureRecord, run_univariate
from src.utils.io import write_json, write_text
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.gallery")

GALLERY_JSON: Path = PATHS.artifacts_figures / "gallery.json"
GALLERY_MD: Path = PATHS.artifacts_figures / "gallery.md"


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def build_gallery(df: pd.DataFrame,
                  mi_scores: dict[str, float] | None = None,
                  family_column: str = "family",
                  timestamp_column: str = "timestamp",
                  out_dir: Path | None = None) -> list[FigureRecord]:
    """Run every EDA module and persist the aggregated gallery.

    Args:
        df: Post-cleaning feature frame *with engineered features*. If
            ``timestamp`` is present it is used for temporal plots; the
            cleaning stage drops it, so the caller should pass a frame
            that still carries it (or use a join against the sample
            Parquet).
        mi_scores: Optional MI scores used to select scatter pairs.
        family_column: Family column name.
        timestamp_column: Timestamp column name (best-effort).
        out_dir: Override the output directory.

    Returns:
        Concatenated list of every :class:`FigureRecord` produced.

    Raises:
        FeatureError: If ``df`` is empty or all figure modules fail.
    """
    if df.empty:
        raise FeatureError("cannot build gallery from an empty DataFrame")

    all_records: list[FigureRecord] = []
    with Timer("eda.gallery") as t:
        module_calls: list[tuple[str, Iterable[FigureRecord]]] = []

        try:
            module_calls.append(("univariate", run_univariate(df, out_dir=out_dir)))
        except FeatureError as exc:
            _LOG.warning("univariate stage failed", extra={"error": str(exc)})

        try:
            module_calls.append(
                ("bivariate", run_bivariate(
                    df, mi_scores=mi_scores, family_column=family_column,
                    out_dir=out_dir,
                ))
            )
        except FeatureError as exc:
            _LOG.warning("bivariate stage failed", extra={"error": str(exc)})

        try:
            module_calls.append(("multivariate", run_multivariate(df, out_dir=out_dir)))
        except FeatureError as exc:
            _LOG.warning("multivariate stage failed", extra={"error": str(exc)})

        try:
            module_calls.append(
                ("signatures", run_signatures(df, family_column=family_column,
                                             out_dir=out_dir))
            )
        except FeatureError as exc:
            _LOG.warning("signatures stage failed", extra={"error": str(exc)})

        try:
            module_calls.append(
                ("sankey", run_sankey(df, family_column=family_column,
                                     out_dir=out_dir))
            )
        except FeatureError as exc:
            _LOG.warning("sankey stage failed", extra={"error": str(exc)})

        try:
            module_calls.append(
                ("temporal", run_temporal(
                    df, family_column=family_column,
                    timestamp_column=timestamp_column, out_dir=out_dir,
                ))
            )
        except FeatureError as exc:
            _LOG.warning("temporal stage failed", extra={"error": str(exc)})

        for stage_name, records in module_calls:
            for record in records:
                all_records.append(record)
            _LOG.info(
                "gallery stage complete",
                extra={"stage": stage_name, "figures": len(list(records))},
            )

    if not all_records:
        raise FeatureError("every EDA module failed; nothing to write")

    _write_gallery(all_records, df=df)
    _LOG.info(
        "gallery written",
        extra={
            "figures": len(all_records),
            "elapsed_seconds": float(t.elapsed or 0.0),
        },
    )
    return all_records


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _write_gallery(records: list[FigureRecord], df: pd.DataFrame) -> None:
    """Write the gallery JSON index and Markdown catalogue.

    Args:
        records: All FigureRecords produced.
        df: Source DataFrame (used only for row counts in the header).

    Side effects:
        Writes ``artifacts/figures/gallery.json`` and
        ``artifacts/figures/gallery.md``.
    """
    payload = {
        "generated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "n_figures": len(records),
        "n_rows": int(len(df)),
        "figures": [r.as_dict() for r in records],
    }
    write_json(payload, GALLERY_JSON, indent=2)
    write_text(_to_markdown(payload), GALLERY_MD)


def _to_markdown(payload: dict) -> str:
    """Render the gallery index as a Markdown document.

    Args:
        payload: The JSON-serialisable gallery payload.

    Returns:
        Markdown string.
    """
    lines: list[str] = []
    lines.append("# EDA Figure Gallery")
    lines.append("")
    lines.append(f"_Generated: {payload['generated_at']}_")
    lines.append(f"_Figures: {payload['n_figures']} · Rows analysed: {payload['n_rows']:,}_")
    lines.append("")
    lines.append("| # | Figure | Objective | PNG | HTML | Explainer key |")
    lines.append("|---|---|---|---|---|---|")
    for i, fig in enumerate(payload["figures"], start=1):
        lines.append(
            "| {i} | {title} | {objective} | [{png}]({png}) | [{html}]({html}) | `{key}` |".format(
                i=i,
                title=_escape_md(str(fig.get("title", ""))),
                objective=_escape_md(str(fig.get("objective", ""))),
                png=fig.get("png_path", ""),
                html=fig.get("html_path", ""),
                key=fig.get("explainer_key", ""),
            )
        )
    lines.append("")
    return "\n".join(lines)


def _escape_md(value: str) -> str:
    """Escape Markdown table-breaking characters.

    Args:
        value: Raw string.

    Returns:
        Escaped string suitable for a Markdown table cell.
    """
    return value.replace("|", "\\|").replace("\n", " ")


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
def load_gallery() -> dict:
    """Load the persisted gallery index.

    Returns:
        Parsed gallery dict.

    Raises:
        FeatureError: If the gallery file is missing or malformed.
    """
    if not GALLERY_JSON.exists():
        raise FeatureError(
            f"gallery index not found: {rel(GALLERY_JSON)}; run pipelines/03_eda.py first"
        )
    try:
        return json.loads(GALLERY_JSON.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureError(f"failed reading gallery index: {exc}") from exc


def iter_figures(gallery: dict | None = None) -> Iterable[dict]:
    """Iterate over figure entries in the gallery payload.

    Args:
        gallery: Optional preloaded gallery dict.

    Yields:
        One dict per figure record.
    """
    payload = gallery if gallery is not None else load_gallery()
    for entry in payload.get("figures", []):
        if isinstance(entry, dict):
            yield entry


def figures_by_explainer_prefix(prefix: str,
                                gallery: dict | None = None) -> list[dict]:
    """Return figure entries whose explainer key starts with ``prefix``.

    Args:
        prefix: Prefix to match, e.g. ``"univariate."``.
        gallery: Optional preloaded gallery.

    Returns:
        List of matching figure dicts.
    """
    return [
        entry for entry in iter_figures(gallery)
        if str(entry.get("explainer_key", "")).startswith(prefix)
    ]