# FILE: src/eda/sankey.py
"""Sankey diagram of source → family → verdict flows.

Visualises the flow from a coarse *source* grouping (typically the raw
dataset file, or source IP subnet if available) through the attack
**family** to the hybrid **verdict** (BENIGN / SUSPICIOUS / MALICIOUS).

If the passed DataFrame contains a ``verdict`` column (produced by
``src.hybrid.fusion``), that is used directly. Otherwise we compute a
verdict proxy from family (benign → BENIGN, everything else → MALICIOUS)
so the Sankey is always renderable during early EDA.

Explanation key: ``"sankey.source_family_verdict"``.

Synopsis objective served: §4.3 EDA "Sankey source→family→verdict";
dashboard page 06.

Side effects: writes PNG + HTML + JSON under ``artifacts/figures/``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.eda.univariate import FigureRecord, _save_figure
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.sankey")

# Fixed colour palette for verdict nodes (professional tones).
_VERDICT_COLORS: dict[str, str] = {
    "BENIGN": "#4C9BE8",
    "SUSPICIOUS": "#F0A93F",
    "MALICIOUS": "#D9534F",
}


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class SankeyPayload:
    """The Sankey node / link payload for re-rendering.

    Attributes:
        labels: Node labels in order (sources, then families, then
            verdicts).
        node_colors: One colour per node.
        link_sources: Indices into ``labels`` for each link's source.
        link_targets: Indices into ``labels`` for each link's target.
        link_values: Row counts per link.
        source_column: Column name used for the source nodes.
        family_column: Column name used for the family nodes.
        verdict_column: Column name used for verdict nodes (``verdict``
            or the derived proxy column name).
    """

    labels: list[str] = field(default_factory=list)
    node_colors: list[str] = field(default_factory=list)
    link_sources: list[int] = field(default_factory=list)
    link_targets: list[int] = field(default_factory=list)
    link_values: list[int] = field(default_factory=list)
    source_column: str = ""
    family_column: str = ""
    verdict_column: str = ""


# --------------------------------------------------------------------------- #
# Computation
# --------------------------------------------------------------------------- #
def _derive_verdict(df: pd.DataFrame,
                    family_column: str,
                    verdict_column: str) -> pd.Series:
    """Return a verdict column, deriving a proxy if missing.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        verdict_column: Desired verdict column name.

    Returns:
        A Series with ``BENIGN`` / ``SUSPICIOUS`` / ``MALICIOUS`` values.

    Raises:
        FeatureError: If neither the verdict nor the family column exists.
    """
    if verdict_column in df.columns:
        return df[verdict_column].astype("string").fillna("SUSPICIOUS")
    if family_column not in df.columns:
        raise FeatureError(
            f"cannot derive verdict: family column {family_column!r} missing"
        )
    proxy = np.where(
        df[family_column].astype("string").str.lower().eq("benign"),
        "BENIGN",
        "MALICIOUS",
    )
    return pd.Series(proxy, index=df.index, name=verdict_column)


def _pick_source_column(df: pd.DataFrame,
                        preferred: Sequence[str]) -> str | None:
    """Return the first available source column from ``preferred``.

    Args:
        df: Input DataFrame.
        preferred: Ordered candidate column names.

    Returns:
        The first matching column name, or ``None`` if none is present.
    """
    for column in preferred:
        if column in df.columns:
            return column
    return None


# --------------------------------------------------------------------------- #
# Figure factory
# --------------------------------------------------------------------------- #
def build_sankey(df: pd.DataFrame,
                 family_column: str = "family",
                 verdict_column: str = "verdict",
                 source_column: str | None = None,
                 max_sources: int = 20,
                 max_rows: int | None = 200_000,
                 random_state: int = 1337) -> tuple[go.Figure, SankeyPayload]:
    """Build a source → family → verdict Sankey diagram.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        verdict_column: Verdict column name (may not exist; a proxy is
            derived in that case).
        source_column: Optional override for the source column. If omitted,
            the first present of ``("src_file", "src_ip", "file")`` is used.
            If none is present, a synthetic ``"all"`` source is created.
        max_sources: Cap on the number of distinct sources kept; the
            remainder is bucketed under ``"(other)"``.
        max_rows: Optional subsample cap.
        random_state: Seed.

    Returns:
        Tuple ``(figure, payload)``.

    Raises:
        FeatureError: If required columns are missing or the frame is empty.
    """
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)]
    if working.empty:
        raise FeatureError("cannot build Sankey from an empty frame")

    # Resolve source column.
    if source_column is not None:
        if source_column not in working.columns:
            raise FeatureError(f"source column {source_column!r} not present")
        source_col = source_column
        sources = working[source_col].astype("string")
    else:
        candidate = _pick_source_column(working, ("src_file", "src_ip", "file"))
        if candidate is None:
            source_col = "__source__"
            sources = pd.Series("all", index=working.index, dtype="string")
        else:
            source_col = candidate
            sources = working[candidate].astype("string")

    # Resolve family + verdict.
    if family_column not in working.columns:
        raise FeatureError(f"family column {family_column!r} missing")
    families = working[family_column].astype("string")
    verdicts = _derive_verdict(working, family_column, verdict_column)

    # Bucket low-volume sources.
    counts = sources.value_counts()
    if len(counts) > max_sources:
        keep = set(counts.head(max_sources).index.tolist())
        sources = sources.where(sources.isin(keep), "(other)")

    # Compose a tidy frame and aggregate.
    tidy = pd.DataFrame(
        {
            "source": sources.astype(str),
            "family": families.astype(str),
            "verdict": verdicts.astype(str),
        }
    ).dropna()
    if tidy.empty:
        raise FeatureError("no rows with source + family + verdict")

    source_to_family = (
        tidy.groupby(["source", "family"]).size().reset_index(name="count")
    )
    family_to_verdict = (
        tidy.groupby(["family", "verdict"]).size().reset_index(name="count")
    )

    # Node label list (order preserved: sources, families, verdicts).
    source_labels = sorted(tidy["source"].unique().tolist())
    family_labels = sorted(tidy["family"].unique().tolist())
    verdict_labels = ["BENIGN", "SUSPICIOUS", "MALICIOUS"]
    verdict_labels = [v for v in verdict_labels if v in set(tidy["verdict"])]

    labels: list[str] = []
    node_colors: list[str] = []
    for s in source_labels:
        labels.append(s)
        node_colors.append("#7A8FA3")
    for f in family_labels:
        labels.append(f)
        node_colors.append("#4C6B85")
    for v in verdict_labels:
        labels.append(v)
        node_colors.append(_VERDICT_COLORS.get(v, "#5C7382"))

    index_map = {label: i for i, label in enumerate(labels)}
    link_sources: list[int] = []
    link_targets: list[int] = []
    link_values: list[int] = []
    for _, row in source_to_family.iterrows():
        link_sources.append(index_map[row["source"]])
        link_targets.append(index_map[row["family"]])
        link_values.append(int(row["count"]))
    for _, row in family_to_verdict.iterrows():
        if row["verdict"] not in index_map:
            continue
        link_sources.append(index_map[row["family"]])
        link_targets.append(index_map[row["verdict"]])
        link_values.append(int(row["count"]))

    # Link colours matched to the target node (visually intuitive).
    link_colors: list[str] = []
    for target_index in link_targets:
        hex_color = node_colors[target_index].lstrip("#")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        link_colors.append(f"rgba({r},{g},{b},0.42)")

    fig = go.Figure(
        data=[
            go.Sankey(
                arrangement="snap",
                node={
                    "label": labels,
                    "color": node_colors,
                    "pad": 14,
                    "thickness": 16,
                    "line": {"color": "rgba(255,255,255,0.25)", "width": 0.5},
                },
                link={
                    "source": link_sources,
                    "target": link_targets,
                    "value": link_values,
                    "color": link_colors,
                },
            )
        ]
    )
    fig.update_layout(
        title=f"Sankey — {source_col} → family → verdict",
        template="plotly_white",
        font={"size": 12},
        height=max(500, 30 * len(labels) + 180),
    )
    payload = SankeyPayload(
        labels=labels,
        node_colors=node_colors,
        link_sources=link_sources,
        link_targets=link_targets,
        link_values=link_values,
        source_column=source_col,
        family_column=family_column,
        verdict_column=verdict_column,
    )
    return fig, payload


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_sankey(df: pd.DataFrame,
               family_column: str = "family",
               verdict_column: str = "verdict",
               out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the Sankey figure and record it.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        verdict_column: Verdict column name (proxy derived if missing).
        out_dir: Override output directory.

    Returns:
        List of :class:`FigureRecord` (single element) or empty if the
        Sankey cannot be built.

    Side effects:
        Writes PNG + HTML + JSON under ``artifacts/figures/``.
    """
    records: list[FigureRecord] = []
    with Timer("eda.sankey") as t:
        try:
            fig, payload = build_sankey(
                df, family_column=family_column, verdict_column=verdict_column,
            )
        except FeatureError as exc:
            _LOG.warning("sankey skipped", extra={"error": str(exc)})
            return records
        records.append(
            _save_figure(
                fig,
                figure_id="sankey_source_family_verdict",
                title="Source → family → verdict",
                objective="§4.3 Source→family→verdict Sankey",
                explainer_key="sankey.source_family_verdict",
                extra={
                    "n_nodes": len(payload.labels),
                    "n_links": len(payload.link_values),
                    "source_column": payload.source_column,
                },
                out_dir=out_dir,
            )
        )
    _LOG.info(
        "sankey written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records