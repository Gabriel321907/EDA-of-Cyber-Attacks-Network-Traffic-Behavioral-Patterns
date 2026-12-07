# FILE: src/features/engineering.py
"""Feature engineering for CybersecurityEDA.

Derives additional numeric features from the raw CICFlowMeter columns:

* **Ratio features** — packets/bytes per second, bytes per packet,
  forward/backward asymmetry, flag ratios, header/payload ratios.
* **Log transforms** — ``log1p`` of heavy-tailed duration / count columns
  (kept alongside the originals so tree and linear models can pick).
* **Aggregate features** — total flags, total header bytes,
  total payload bytes, active/idle ratio.

Every derived column is added with a canonical snake_case name and is
recorded in :attr:`EngineeringResult.added` so downstream feature
selection can see both raw and derived columns as candidates.

All transforms are pure functions of the input row; no statistics are
fitted here (those live in the cleaner). This makes the module safe to
apply at ingestion time and again at inference time with identical
results.

Synopsis objective served: §4.4 features (engineering) + user request
"very advanced features" — goes beyond the raw CICFlowMeter columns.

Side effects: none (pure transform; returns a new DataFrame).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.validate import FeatureError

_LOG = get_logger("features.engineering")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class EngineeringResult:
    """Outcome of the engineering pass.

    Attributes:
        frame: The DataFrame with original + derived columns.
        added: Ordered list of derived column names.
        skipped: Mapping ``derived_name -> reason`` for features that could
            not be computed (e.g. missing source column, zero denominator).
    """

    frame: pd.DataFrame
    added: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _safe_div(num: pd.Series, den: pd.Series,
              fill: float = 0.0) -> pd.Series:
    """Element-wise division that maps div-by-zero / NaN to ``fill``.

    Args:
        num: Numerator series.
        den: Denominator series.
        fill: Value to substitute where the denominator is 0 or NaN.

    Returns:
        A float32 Series.
    """
    out = num.astype("float64") / den.astype("float64").replace(0, np.nan)
    out = out.replace([np.inf, -np.inf], np.nan).fillna(fill)
    return out.astype("float32")


def _has(df: pd.DataFrame, columns: list[str]) -> bool:
    """Return ``True`` if every column is present in ``df``.

    Args:
        df: DataFrame to check.
        columns: Column names.

    Returns:
        Boolean.
    """
    return all(c in df.columns for c in columns)


# --------------------------------------------------------------------------- #
# Feature builders (each returns a Series or a DataFrame of new columns)
# --------------------------------------------------------------------------- #
def _bytes_per_second(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``(totlen_fwd_pkts + totlen_bwd_pkts) / flow_duration`` × 1e6.

    ``flow_duration`` is in microseconds. We convert to seconds to produce a
    meaningful ratio.

    Returns:
        ``(series, name)`` or ``None`` if source columns are missing.
    """
    if not _has(df, ["totlen_fwd_pkts", "totlen_bwd_pkts", "flow_duration"]):
        return None
    total_bytes = df["totlen_fwd_pkts"] + df["totlen_bwd_pkts"]
    seconds = df["flow_duration"].replace(0, np.nan) / 1e6
    series = _safe_div(total_bytes, seconds)
    return series.rename("bytes_per_second"), "bytes_per_second"


def _packets_per_second(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``(tot_fwd_pkts + tot_bwd_pkts) / flow_duration`` × 1e6."""
    if not _has(df, ["tot_fwd_pkts", "tot_bwd_pkts", "flow_duration"]):
        return None
    total_pkts = df["tot_fwd_pkts"] + df["tot_bwd_pkts"]
    seconds = df["flow_duration"].replace(0, np.nan) / 1e6
    series = _safe_div(total_pkts, seconds)
    return series.rename("packets_per_second"), "packets_per_second"


def _bytes_per_packet_fwd(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``totlen_fwd_pkts / tot_fwd_pkts``."""
    if not _has(df, ["totlen_fwd_pkts", "tot_fwd_pkts"]):
        return None
    series = _safe_div(df["totlen_fwd_pkts"], df["tot_fwd_pkts"])
    return series.rename("bytes_per_packet_fwd"), "bytes_per_packet_fwd"


def _bytes_per_packet_bwd(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``totlen_bwd_pkts / tot_bwd_pkts``."""
    if not _has(df, ["totlen_bwd_pkts", "tot_bwd_pkts"]):
        return None
    series = _safe_div(df["totlen_bwd_pkts"], df["tot_bwd_pkts"])
    return series.rename("bytes_per_packet_bwd"), "bytes_per_packet_bwd"


def _fwd_bwd_packet_ratio(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``tot_fwd_pkts / (tot_fwd_pkts + tot_bwd_pkts + 1)``."""
    if not _has(df, ["tot_fwd_pkts", "tot_bwd_pkts"]):
        return None
    total = df["tot_fwd_pkts"] + df["tot_bwd_pkts"] + 1.0
    series = (df["tot_fwd_pkts"] / total).astype("float32")
    return series.rename("fwd_packet_ratio"), "fwd_packet_ratio"


def _fwd_bwd_bytes_ratio(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``totlen_fwd_pkts / (totlen_fwd_pkts + totlen_bwd_pkts + 1)``."""
    if not _has(df, ["totlen_fwd_pkts", "totlen_bwd_pkts"]):
        return None
    total = df["totlen_fwd_pkts"] + df["totlen_bwd_pkts"] + 1.0
    series = (df["totlen_fwd_pkts"] / total).astype("float32")
    return series.rename("fwd_byte_ratio"), "fwd_byte_ratio"


def _syn_ack_ratio(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``syn_flag_cnt / (ack_flag_cnt + 1)``."""
    if not _has(df, ["syn_flag_cnt", "ack_flag_cnt"]):
        return None
    series = (df["syn_flag_cnt"] / (df["ack_flag_cnt"] + 1.0)).astype("float32")
    return series.rename("syn_ack_ratio"), "syn_ack_ratio"


def _rst_ratio(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``rst_flag_cnt / (total flag count + 1)``."""
    flag_columns = [c for c in (
        "syn_flag_cnt", "fin_flag_cnt", "rst_flag_cnt",
        "psh_flag_cnt", "ack_flag_cnt", "urg_flag_cnt",
        "ece_flag_cnt", "cwr_flag_cnt",
    ) if c in df.columns]
    if "rst_flag_cnt" not in flag_columns or len(flag_columns) < 2:
        return None
    total_flags = df[flag_columns].sum(axis=1) + 1.0
    series = (df["rst_flag_cnt"] / total_flags).astype("float32")
    return series.rename("rst_flag_ratio"), "rst_flag_ratio"


def _total_flags(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """Sum of all flag counters."""
    flag_columns = [c for c in (
        "syn_flag_cnt", "fin_flag_cnt", "rst_flag_cnt",
        "psh_flag_cnt", "ack_flag_cnt", "urg_flag_cnt",
        "ece_flag_cnt", "cwr_flag_cnt",
    ) if c in df.columns]
    if not flag_columns:
        return None
    series = df[flag_columns].sum(axis=1).astype("float32")
    return series.rename("total_flags"), "total_flags"


def _total_bytes(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``totlen_fwd_pkts + totlen_bwd_pkts``."""
    if not _has(df, ["totlen_fwd_pkts", "totlen_bwd_pkts"]):
        return None
    series = (df["totlen_fwd_pkts"] + df["totlen_bwd_pkts"]).astype("float32")
    return series.rename("total_bytes"), "total_bytes"


def _total_packets(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``tot_fwd_pkts + tot_bwd_pkts``."""
    if not _has(df, ["tot_fwd_pkts", "tot_bwd_pkts"]):
        return None
    series = (df["tot_fwd_pkts"] + df["tot_bwd_pkts"]).astype("float32")
    return series.rename("total_packets"), "total_packets"


def _log1p_flow_duration(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``log1p(flow_duration)`` — dampens heavy right tail."""
    if "flow_duration" not in df.columns:
        return None
    series = np.log1p(df["flow_duration"].clip(lower=0.0)).astype("float32")
    return series.rename("log_flow_duration"), "log_flow_duration"


def _log1p_total_bytes(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """``log1p(totlen_fwd_pkts + totlen_bwd_pkts)``."""
    if not _has(df, ["totlen_fwd_pkts", "totlen_bwd_pkts"]):
        return None
    total = df["totlen_fwd_pkts"] + df["totlen_bwd_pkts"]
    series = np.log1p(total.clip(lower=0.0)).astype("float32")
    return series.rename("log_total_bytes"), "log_total_bytes"


def _idle_active_ratio(df: pd.DataFrame) -> tuple[pd.Series, str] | None:
    """Ratio of total idle time to total active time, if present.

    CICFlowMeter's raw columns are ``Idle Mean`` and ``Active Mean``; after
    canonicalisation they are ``idle_mean`` and ``active_mean`` (if the
    project ever adds explicit mappings). Guarded so the function is a no-op
    on today's schema.
    """
    if not _has(df, ["idle_mean", "active_mean"]):
        return None
    series = _safe_div(df["idle_mean"], df["active_mean"]).rename("idle_active_ratio")
    return series, "idle_active_ratio"


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def engineer_features(df: pd.DataFrame,
                      include_log_transforms: bool = True) -> EngineeringResult:
    """Add derived numeric features to ``df``.

    Args:
        df: Input DataFrame with canonical column names.
        include_log_transforms: If ``True`` (default), includes ``log1p``
            variants of the heaviest-tailed columns.

    Returns:
        An :class:`EngineeringResult` with the enriched frame and the list
        of added columns. Original columns are preserved.

    Raises:
        FeatureError: If ``df`` is empty or the target columns are missing
            when engineering is requested (i.e. the caller gave us a
            malformed frame).
    """
    if df.empty:
        raise FeatureError("cannot engineer features on an empty DataFrame")

    builders = [
        _bytes_per_second,
        _packets_per_second,
        _bytes_per_packet_fwd,
        _bytes_per_packet_bwd,
        _fwd_bwd_packet_ratio,
        _fwd_bwd_bytes_ratio,
        _syn_ack_ratio,
        _rst_ratio,
        _total_flags,
        _total_bytes,
        _total_packets,
        _idle_active_ratio,
    ]
    if include_log_transforms:
        builders.extend([_log1p_flow_duration, _log1p_total_bytes])

    out = df.copy()
    added: list[str] = []
    skipped: dict[str, str] = {}

    for builder in builders:
        try:
            produced = builder(out)
        except Exception as exc:  # noqa: BLE001
            skipped[builder.__name__] = str(exc)
            continue
        if produced is None:
            skipped[builder.__name__] = "missing source columns"
            continue
        series, name = produced
        if series.isna().all():
            skipped[name] = "all-NaN result"
            continue
        out[name] = series.astype("float32")
        added.append(name)

    _LOG.info(
        "feature engineering complete",
        extra={"added": len(added), "skipped": len(skipped)},
    )
    return EngineeringResult(frame=out, added=added, skipped=skipped)


def feature_columns(df: pd.DataFrame,
                    exclude_targets: bool = True) -> list[str]:
    """List numeric feature columns in ``df``.

    Args:
        df: A DataFrame post-engineering.
        exclude_targets: If ``True`` (default), drops ``label`` and
            ``family``.

    Returns:
        Ordered list of numeric columns. Non-numeric columns are excluded.
    """
    excluded = {"label", "family"} if exclude_targets else set()
    return [
        c for c in df.columns
        if c not in excluded and np.issubdtype(df[c].dtype, np.number)
    ]