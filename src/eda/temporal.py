# FILE: src/eda/temporal.py
"""Temporal EDA plots.

Provides:

* :func:`hour_of_day_heatmap` — family × hour-of-day heatmap of traffic
  volume (synopsis §4.3 "hour-of-day traffic heatmap").
* :func:`family_timeline` — per-family volume curves across time, either
  per-file or aggregated, useful for the "time machine" replay.
* :func:`family_hourly_stacked` — stacked bar of family counts per hour.
* :func:`run_temporal` — high-level runner that writes the required
  temporal figures.

The input DataFrame must contain a ``timestamp`` column (or, if it was
dropped during cleaning, the caller should feed the pre-cleaning sample
Parquet which preserves it — the pipeline does exactly that).

Explanation keys follow the convention ``"temporal.*"``.

Synopsis objective served: §4.3 EDA temporal stage; dashboard page 06
and the Time Machine replay feature.

Side effects: writes PNG + HTML + JSON under ``artifacts/figures/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.eda.univariate import FigureRecord, _save_figure
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("eda.temporal")


# --------------------------------------------------------------------------- #
# Timestamp parsing
# --------------------------------------------------------------------------- #
def _parse_timestamp(series: pd.Series) -> pd.Series:
    """Parse the ``timestamp`` column robustly.

    CICFlowMeter emits timestamps in two formats across files:
    ``DD/MM/YYYY HH:MM:SS`` and ``DD/MM/YYYY HH:MM``. Some files carry a
    trailing AM/PM segment. We try the strict format first, then a
    dateutil-style fallback.

    Args:
        series: Raw ``timestamp`` column (may be datetime already).

    Returns:
        A timezone-naive ``datetime64[ns]`` Series. Unparseable values
        become NaT.

    Raises:
        FeatureError: If the column cannot be parsed at all.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.tz_localize(None) if series.dt.tz is not None else series
    try:
        parsed = pd.to_datetime(series, format="%d/%m/%Y %H:%M:%S", errors="coerce")
    except (ValueError, TypeError):
        parsed = pd.Series(pd.NaT, index=series.index)
    if parsed.notna().sum() == 0:
        try:
            parsed = pd.to_datetime(series, format="%d/%m/%Y %H:%M", errors="coerce")
        except (ValueError, TypeError):
            parsed = pd.Series(pd.NaT, index=series.index)
    if parsed.notna().sum() == 0:
        try:
            parsed = pd.to_datetime(series, errors="coerce", dayfirst=True)
        except (ValueError, TypeError) as exc:
            raise FeatureError(f"failed parsing timestamps: {exc}") from exc
    return parsed


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def hour_of_day_heatmap(df: pd.DataFrame,
                        family_column: str = "family",
                        timestamp_column: str = "timestamp") -> go.Figure:
    """Family × hour-of-day heatmap of flow volume.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        timestamp_column: Timestamp column name.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing or cannot be parsed.
    """
    if timestamp_column not in df.columns:
        raise FeatureError(f"missing timestamp column {timestamp_column!r}")
    if family_column not in df.columns:
        raise FeatureError(f"missing family column {family_column!r}")
    ts = _parse_timestamp(df[timestamp_column])
    hour = ts.dt.hour
    working = pd.DataFrame(
        {"family": df[family_column].astype("string"), "hour": hour}
    ).dropna()
    if working.empty:
        raise FeatureError("no rows with a valid timestamp + family pair")
    pivot = (
        working.groupby(["family", "hour"]).size().unstack(fill_value=0)
        .reindex(columns=list(range(24)), fill_value=0)
    )
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot.to_numpy(),
            x=[f"{h:02d}:00" for h in range(24)],
            y=pivot.index.astype(str).tolist(),
            colorscale="Cividis",
            colorbar={"title": "Flows"},
            hovertemplate="Family=%{y}<br>Hour=%{x}<br>Flows=%{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Family × hour-of-day traffic volume",
        xaxis_title="Hour of day (UTC)",
        yaxis_title="Family",
        template="plotly_white",
        height=max(320, 45 * len(pivot.index) + 120),
    )
    return fig


def family_timeline(df: pd.DataFrame,
                    family_column: str = "family",
                    timestamp_column: str = "timestamp",
                    freq: str = "5min",
                    max_points: int = 2_000) -> go.Figure:
    """Per-family volume curve over time.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        timestamp_column: Timestamp column name.
        freq: Resample frequency (e.g. ``"5min"``, ``"1H"``).
        max_points: Cap on points per trace (rarely hit at ``5min``).

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing or timestamps cannot
            be parsed.
    """
    if timestamp_column not in df.columns or family_column not in df.columns:
        raise FeatureError("missing timestamp or family column")
    ts = _parse_timestamp(df[timestamp_column])
    working = pd.DataFrame(
        {"family": df[family_column].astype("string"), "timestamp": ts}
    ).dropna()
    if working.empty:
        raise FeatureError("no rows with a valid timestamp + family pair")
    working = working.set_index("timestamp").sort_index()
    resampled = (
        working.groupby("family")
        .resample(freq)
        .size()
        .rename("count")
        .reset_index()
    )
    fig = go.Figure()
    for family, group in resampled.groupby("family", sort=True):
        if len(group) > max_points:
            step = max(1, len(group) // max_points)
            group = group.iloc[::step]
        fig.add_trace(
            go.Scatter(
                x=group["timestamp"],
                y=group["count"],
                mode="lines",
                name=str(family),
                line={"width": 2},
            )
        )
    fig.update_layout(
        title=f"Traffic volume per family over time ({freq} buckets)",
        xaxis_title="Timestamp (UTC)",
        yaxis_title="Flows / bucket",
        template="plotly_white",
        legend_title_text="Family",
    )
    return fig


def family_hourly_stacked(df: pd.DataFrame,
                          family_column: str = "family",
                          timestamp_column: str = "timestamp") -> go.Figure:
    """Stacked bar of family counts per hour.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        timestamp_column: Timestamp column name.

    Returns:
        A Plotly :class:`go.Figure`.

    Raises:
        FeatureError: If required columns are missing.
    """
    if timestamp_column not in df.columns or family_column not in df.columns:
        raise FeatureError("missing timestamp or family column")
    ts = _parse_timestamp(df[timestamp_column])
    working = pd.DataFrame(
        {"family": df[family_column].astype("string"), "hour": ts.dt.hour}
    ).dropna()
    if working.empty:
        raise FeatureError("no rows with a valid timestamp + family pair")
    grouped = working.groupby(["hour", "family"]).size().reset_index(name="count")
    fig = px.bar(
        grouped,
        x="hour",
        y="count",
        color="family",
        barmode="stack",
        labels={"hour": "Hour of day (UTC)", "count": "Flows"},
    )
    fig.update_layout(
        title="Family counts per hour of day",
        template="plotly_white",
        legend_title_text="Family",
    )
    return fig


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
def run_temporal(df: pd.DataFrame,
                 family_column: str = "family",
                 timestamp_column: str = "timestamp",
                 out_dir: Path | None = None) -> list[FigureRecord]:
    """Generate the temporal figure suite.

    Args:
        df: Input DataFrame *with a timestamp column* (pre-cleaning sample
            or the full sample Parquet).
        family_column: Family column name.
        timestamp_column: Timestamp column name.
        out_dir: Override the output directory.

    Returns:
        List of :class:`FigureRecord`. If no timestamp column is present,
        returns an empty list and logs a warning (temporal EDA is
        best-effort because the cleaned feature frame intentionally drops
        it).

    Side effects:
        Writes PNG + HTML + JSON under ``artifacts/figures/``.
    """
    if timestamp_column not in df.columns:
        _LOG.warning("temporal EDA skipped — no timestamp column")
        return []
    records: list[FigureRecord] = []
    with Timer("eda.temporal") as t:
        try:
            heatmap = hour_of_day_heatmap(df, family_column=family_column,
                                         timestamp_column=timestamp_column)
            records.append(
                _save_figure(
                    heatmap,
                    figure_id="temporal_hour_of_day_heatmap",
                    title="Family × hour-of-day traffic volume",
                    objective="§4.3 Hour-of-day traffic heatmap",
                    explainer_key="temporal.hour_of_day_heatmap",
                    extra={"rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
        except FeatureError as exc:
            _LOG.warning("hour-of-day heatmap skipped", extra={"error": str(exc)})

        try:
            timeline = family_timeline(df, family_column=family_column,
                                       timestamp_column=timestamp_column)
            records.append(
                _save_figure(
                    timeline,
                    figure_id="temporal_family_timeline",
                    title="Traffic volume per family over time",
                    objective="§4.3 Temporal per-family volume",
                    explainer_key="temporal.family_timeline",
                    extra={"rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
        except FeatureError as exc:
            _LOG.warning("family timeline skipped", extra={"error": str(exc)})

        try:
            stacked = family_hourly_stacked(df, family_column=family_column,
                                            timestamp_column=timestamp_column)
            records.append(
                _save_figure(
                    stacked,
                    figure_id="temporal_family_hourly_stacked",
                    title="Family counts per hour of day",
                    objective="§4.3 Temporal distribution per hour",
                    explainer_key="temporal.family_hourly_stacked",
                    extra={"rows": int(len(df))},
                    out_dir=out_dir,
                )
            )
        except FeatureError as exc:
            _LOG.warning("hourly stacked bar skipped", extra={"error": str(exc)})

    _LOG.info(
        "temporal figures written",
        extra={"count": len(records), "elapsed_seconds": float(t.elapsed or 0.0)},
    )
    return records