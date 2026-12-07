# FILE: src/eda/signatures.py
"""Attack signature visualisations.

Produces:

* :func:`family_radar` — per-family radar / polar bar chart on a curated
  set of "signature" features (rate, size, flag mix, asymmetry). Synposis
  §4.3 requires "per-family radar signature chart".
* :func:`family_profile_heatmap` — a normalised family × feature heatmap
  using z-scored medians, an easier-to-read companion to the radar.
* :func:`family_signature_table` — a tidy DataFrame of the numeric
  signature values, consumed by the dashboard and PDF.

The signature features are curated (not the full feature set) so the radar
stays interpretable. Missing features are handled gracefully — the
function skips them and records the skip.

Explanation keys follow the convention ``"signatures.*"``.

Synopsis objective served: §4.3 EDA — per-family radar signature chart;
dashboard page 06 (Attack Signatures).

Side effects: writes PNG + HTML + JSON under ``artifacts/figures/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.paths import PATHS
from src.eda.univariate import FigureRecord, _save_figure
from src.utils.io import write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.signatures")

# Curated signature features. Missing ones are skipped at runtime.
_SIGNATURE_FEATURES: tuple[str, ...] = (
    "bytes_per_second",
    "packets_per_second",
    "bytes_per_packet_fwd",
    "bytes_per_packet_bwd",
    "fwd_packet_ratio",
    "fwd_byte_ratio",
    "syn_ack_ratio",
    "rst_flag_ratio",
    "total_flags",
    "total_bytes",
    "total_packets",
    "flow_duration",
)

SIGNATURE_TABLE_PATH: Path = PATHS.artifacts_figures / "family_signature_table.parquet"


# --------------------------------------------------------------------------- #
# Computation
# --------------------------------------------------------------------------- #
def family_signature_table(df: pd.DataFrame,
                           family_column: str = "family",
                           features: Iterable[str] | None = None,
                           use_median: bool = True,
                           max_rows: int | None = 100_000,
                           random_state: int = 1337) -> pd.DataFrame:
    """Return a family × feature signature table (medians or means).

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        features: Candidate features; defaults to :data:`_SIGNATURE_FEATURES`.
        use_median: If ``True`` (default) use the median (robust); otherwise
            use the mean.
        max_rows: Optional subsample cap.
        random_state: Seed for subsample.

    Returns:
        A DataFrame indexed by family with one column per available feature.

    Raises:
        FeatureError: If the family column is missing or no signature
        feature is available.
    """
    if family_column not in df.columns:
        raise FeatureError(f"family column {family_column!r} missing")
    candidates = list(features) if features is not None else list(_SIGNATURE_FEATURES)
    available = [
        f for f in candidates
        if f in df.columns and np.issubdtype(df[f].dtype, np.number)
    ]
    if not available:
        raise FeatureError("no signature feature available in DataFrame")
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)]
    grouped = working.groupby(family_column)[available]
    table = grouped.median(numeric_only=True) if use_median else grouped.mean(numeric_only=True)
    table = table.astype("float64").fillna(0.0)
    return table


def _normalise_table(table: pd.DataFrame) -> pd.DataFrame:
    """Z-score each *column* so features are comparable on a radar plot.

    Args:
        table: Family × feature table.

    Returns:
        Z-scored table with NaNs and infinities replaced by 0.
    """
    if table.empty:
        return table.copy()
    means = table.mean(axis=0)
    stds = table.std(axis=0).replace(0, 1.0).fillna(1.0)
    scaled = (table - means) / stds
    return scaled.fillna(0.0)


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def family_radar(table: pd.DataFrame,
                 z_score: bool = True,
                 normalise_columns: bool = True) -> go.Figure:
    """Polar radar chart of per-family signature profiles.

    Args:
        table: Family × feature table (as returned by
            :func:`family_signature_table`).
        z_score: If ``True`` (default), z-score each feature column so the
            shapes are comparable. Requires ``normalise_columns``.
        normalise_columns: Kept for API clarity; currently redundant with
            ``z_score``.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If the table is empty.
    """
    if table.empty:
        raise FeatureError("cannot build radar chart from an empty table")
    display = _normalise_table(table) if z_score and normalise_columns else table.copy()
    features = list(display.columns)
    fig = go.Figure()
    for family in display.index:
        values = display.loc[family].to_numpy(dtype="float64").tolist()
        # Close the loop for a proper radar polygon.
        theta = features + [features[0]]
        r = values + [values[0]]
        fig.add_trace(
            go.Scatterpolar(
                r=r,
                theta=theta,
                mode="lines",
                fill="toself",
                name=str(family),
                opacity=0.55,
            )
        )
    fig.update_layout(
        title="Per-family signature profile (z-scored medians)",
        template="plotly_white",
        polar={
            "radialaxis": {"visible": True, "ticksuffix": ""},
            "bgcolor": "rgba(0,0,0,0)",
        },
        legend={"title": "Family"},
    )
    return fig


def family_profile_heatmap(table: pd.DataFrame,
                           z_score: bool = True) -> go.Figure:
    """Family × feature heatmap of signature values.

    Args:
        table: Family × feature table.
        z_score: Z-score each feature column for readability.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If the table is empty.
    """
    if table.empty:
        raise FeatureError("cannot build heatmap from an empty table")
    display = _normalise_table(table) if z_score else table.copy()
    fig = go.Figure(
        data=go.Heatmap(
            z=display.to_numpy(),
            x=list(display.columns),
            y=list(display.index),
            colorscale="RdBu",
            zmid=0.0,
            colorbar={"title": "z-score"},
            hovertemplate=(
                "Family=%{y}<br>Feature=%{x}<br>z=%{z:.3f}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="Family signature heatmap (z-scored medians)",
        template="plotly_white",
        xaxis={"tickangle": -45},
        height=max(360, 45 * len(display.index) + 120),
    )
    return fig


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_signatures(df: pd.DataFrame,
                   family_column: str = "family",
                   out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the attack-signature figure suite.

    Args:
        df: Input DataFrame with engineered features (post-cleaning).
        family_column: Family column name.
        out_dir: Override output directory.

    Returns:
        List of :class:`FigureRecord`.

    Side effects:
        Writes the figures, plus the signature table as
        ``artifacts/figures/family_signature_table.parquet``.

    Raises:
        FeatureError: If the table cannot be built.
    """
    records: list[FigureRecord] = []
    with Timer("eda.signatures") as t:
        try:
            table = family_signature_table(df, family_column=family_column)
        except FeatureError as exc:
            _LOG.warning("signature table skipped", extra={"error": str(exc)})
            return records
        SIGNATURE_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
        write_parquet(table.reset_index(), SIGNATURE_TABLE_PATH)

        radar = family_radar(table)
        records.append(
            _save_figure(
                radar,
                figure_id="signatures_family_radar",
                title="Per-family signature profile (radar)",
                objective="§4.3 Per-family radar signature chart",
                explainer_key="signatures.family_radar",
                extra={"features": list(table.columns), "families": list(table.index)},
                out_dir=out_dir,
            )
        )
        heatmap = family_profile_heatmap(table)
        records.append(
            _save_figure(
                heatmap,
                figure_id="signatures_family_profile_heatmap",
                title="Family signature heatmap",
                objective="§4.3 Family signature heatmap",
                explainer_key="signatures.family_profile_heatmap",
                extra={"features": list(table.columns), "families": list(table.index)},
                out_dir=out_dir,
            )
        )
    _LOG.info(
        "signature figures written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records


def load_signature_table() -> pd.DataFrame:
    """Load the persisted signature table.

    Returns:
        Family × feature DataFrame (``family`` column kept as the index).

    Raises:
        FeatureError: If the file is missing.
    """
    if not SIGNATURE_TABLE_PATH.exists():
        raise FeatureError(
            f"signature table not found: {SIGNATURE_TABLE_PATH}"
        )
    df = pd.read_parquet(SIGNATURE_TABLE_PATH)
    if "family" in df.columns:
        df = df.set_index("family")
    return df


def available_signature_features(df: pd.DataFrame) -> list[str]:
    """Return the signature features actually present in ``df``.

    Args:
        df: Input DataFrame.

    Returns:
        Ordered list of present features from :data:`_SIGNATURE_FEATURES`.
    """
    return [
        f for f in _SIGNATURE_FEATURES
        if f in df.columns and np.issubdtype(df[f].dtype, np.number)
    ]