# FILE: src/ingest/schema.py
"""Canonical schema and label normalisation for CSE-CIC-IDS2018.

This module is the single place that knows about:

* The exact header strings emitted by CICFlowMeter (UTF-8 BOM, leading and
  trailing spaces on the label column, inconsistent spacing across files).
* The ``Infinity``/``-Infinity``/``NaN`` string sentinels that must be
  treated as numeric NULL / inf.
* The raw-to-canonical label mapping in ``config/labels.yaml``.

Every loader call must go through :func:`read_and_normalise_header` and
:func:`normalise_label_series`. If anything is off, we raise a typed
:class:`SchemaError` / :class:`UnknownLabelError` rather than silently
coercing.

Synopsis objective served: §4.1 ingest — schema traps (BOM, label aliases,
string inf/NaN values) must be handled explicitly before anything else.

Side effects: reads ``config/labels.yaml`` once and caches the mapping.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Final, Iterable

import numpy as np
import pandas as pd

from src.utils.io import load_labels
from src.utils.logger import get_logger
from src.utils.validate import (
    SchemaError,
    UnknownLabelError,
    require_columns,
)

_LOG = get_logger("ingest.schema")


# --------------------------------------------------------------------------- #
# Column-name canonicalisation
# --------------------------------------------------------------------------- #
_RAW_TO_CANONICAL: Final[dict[str, str]] = {
    # --- label variants ---------------------------------------------------- #
    "Label": "label",
    " Label": "label",
    "Label ": "label",
    " Label ": "label",
    "label": "label",
    # --- identifiers ------------------------------------------------------- #
    "Flow ID": "flow_id",
    "Src IP": "src_ip",
    "Src Port": "src_port",
    "Dst IP": "dst_ip",
    "Dst Port": "dst_port",
    "Protocol": "protocol",
    "Timestamp": "timestamp",
    # --- duration / timing -------------------------------------------------- #
    "Flow Duration": "flow_duration",
    "Fwd IAT Tot": "fwd_iat_tot",
    "Bwd IAT Tot": "bwd_iat_tot",
    # --- packet / byte counts ---------------------------------------------- #
    "Tot Fwd Pkts": "tot_fwd_pkts",
    "Tot Bwd Pkts": "tot_bwd_pkts",
    "TotLen Fwd Pkts": "totlen_fwd_pkts",
    "TotLen Bwd Pkts": "totlen_bwd_pkts",
}

IDENTIFIER_COLUMNS: Final[tuple[str, ...]] = (
    "flow_id", "src_ip", "src_port", "dst_ip", "dst_port",
    "protocol", "timestamp",
)

NON_FEATURE_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp", "flow_id", "src_ip", "dst_ip",
)

FAMILY_IDS: Final[tuple[str, ...]] = (
    "benign", "brute_force", "dos", "ddos",
    "web", "infiltration", "botnet", "heartbleed",
)

_INF_TOKENS: Final[frozenset[str]] = frozenset(
    {"infinity", "-infinity", "inf", "-inf", "+inf", "-inf", "Inf", "-Inf"}
)

_NAN_TOKENS: Final[frozenset[str]] = frozenset(
    {"nan", "na", "n/a", "none", "null", ""}
)


# --------------------------------------------------------------------------- #
# Header normalisation
# --------------------------------------------------------------------------- #
def _sanitise_unknown(name: str) -> str:
    """Sanitise a header we do not explicitly recognise.

    Args:
        name: Raw column name from the CSV.

    Returns:
        Lower-case, underscore-separated, ASCII-safe identifier. Collisions
        are resolved by the caller (see :func:`canonical_headers`).
    """
    cleaned = name.strip().lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", cleaned)
    cleaned = cleaned.strip("_")
    if not cleaned:
        cleaned = "unnamed"
    return cleaned


def canonical_headers(raw_headers: Iterable[str]) -> dict[str, str]:
    """Build a ``raw -> canonical`` header mapping for one file.

    Args:
        raw_headers: The literal header row as emitted by the CSV reader
            (BOM already stripped via ``utf-8-sig``).

    Returns:
        Mapping from every raw header to a unique canonical name. Known
        headers use their explicit canonical form; unknown headers are
        sanitised and, if necessary, disambiguated with a numeric suffix.

    Raises:
        SchemaError: If the ``label`` column cannot be located.
    """
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for raw in raw_headers:
        if raw in _RAW_TO_CANONICAL:
            canonical = _RAW_TO_CANONICAL[raw]
        elif raw.strip() in _RAW_TO_CANONICAL:
            canonical = _RAW_TO_CANONICAL[raw.strip()]
        else:
            canonical = _sanitise_unknown(raw)
        candidate = canonical
        suffix = 1
        while candidate in used:
            suffix += 1
            candidate = f"{canonical}_{suffix}"
        used.add(candidate)
        mapping[raw] = candidate
    if "label" not in mapping.values():
        raise SchemaError(
            f"could not locate label column; raw headers={list(raw_headers)[:6]}..."
        )
    return mapping


def rename_columns(df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """Return ``df`` with columns renamed per ``mapping``.

    Args:
        df: DataFrame read directly from the CSV.
        mapping: ``raw -> canonical`` mapping from :func:`canonical_headers`.

    Returns:
        A new DataFrame (no mutation of ``df``).
    """
    return df.rename(columns=mapping)


# --------------------------------------------------------------------------- #
# String sentinel coercion
# --------------------------------------------------------------------------- #
def replace_string_sentinels(df: pd.DataFrame,
                             columns: Iterable[str] | None = None) -> pd.DataFrame:
    """Coerce ``"Infinity"`` / ``"-Infinity"`` / ``"NaN"`` strings to numbers.

    Runs in-place on a copy: for each column, values that are literally one
    of the sentinels become ``np.inf``, ``-np.inf`` or ``np.nan``. Numeric
    columns are then re-cast to ``float32`` (the pipeline-wide numeric
    dtype).

    Args:
        df: DataFrame to sanitise.
        columns: Optional subset; defaults to every object-dtype column.

    Returns:
        A new DataFrame with sanitised columns. Non-numeric columns that had
        no sentinel matches are left untouched.
    """
    out = df.copy()
    target_columns: list[str]
    if columns is None:
        target_columns = [
            c for c in out.columns if pd.api.types.is_object_dtype(out[c])
        ]
    else:
        target_columns = list(columns)

    for column in target_columns:
        series = out[column]
        if not pd.api.types.is_object_dtype(series):
            continue
        as_str = series.astype("string")
        lowered = as_str.str.strip().str.lower()
        mask_inf_pos = lowered.isin({t.lower() for t in _INF_TOKENS if not t.startswith("-")})
        mask_inf_neg = lowered.isin({t.lstrip("-").lower() for t in _INF_TOKENS if t.startswith("-")})
        mask_nan = lowered.isin(_NAN_TOKENS)
        if not (mask_inf_pos.any() or mask_inf_neg.any() or mask_nan.any()):
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().any() or series.isna().all():
                out[column] = numeric.astype("float32", errors="ignore")
            continue
        
        numeric = pd.to_numeric(series, errors="coerce").astype("float64")
        # Use numpy boolean arrays directly to avoid pandas extension-dtype issues
        mask_inf_pos_arr = np.asarray(mask_inf_pos.fillna(False), dtype=bool)
        mask_inf_neg_arr = np.asarray(mask_inf_neg.fillna(False), dtype=bool)
        mask_nan_arr = np.asarray(mask_nan.fillna(False), dtype=bool)
        numeric.iloc[mask_inf_pos_arr] = np.inf
        numeric.iloc[mask_inf_neg_arr] = -np.inf
        numeric.iloc[mask_nan_arr] = np.nan
        numeric[series.isna()] = np.nan
        out[column] = numeric.astype("float32")
    return out


def coerce_numeric_columns(df: pd.DataFrame,
                           exclude: Iterable[str] = ("label",),
                           dtype: str = "float32") -> pd.DataFrame:
    """Downcast every non-excluded column to a numeric dtype.

    Args:
        df: Input DataFrame.
        exclude: Columns to leave untouched (e.g. string labels).
        dtype: Target numeric dtype (default ``float32`` to halve memory).

    Returns:
        A new DataFrame with numeric columns downcast. Columns that fail
        coercion entirely are left unchanged and a warning is logged.
    """
    out = df.copy()
    excluded = set(exclude)
    for column in out.columns:
        if column in excluded:
            continue
        if not pd.api.types.is_numeric_dtype(out[column]):
            try:
                coerced = pd.to_numeric(out[column], errors="raise")
                out[column] = coerced.astype(dtype)
            except (ValueError, TypeError):
                _LOG.warning("could not coerce column to numeric",
                             extra={"column": column})
    return out


# --------------------------------------------------------------------------- #
# Label normalisation
# --------------------------------------------------------------------------- #
def _normalise_key(raw: str) -> str:
    """Collapse whitespace, strip, and lower-case a raw label for matching.

    Args:
        raw: Raw label string as it appears in the CSV.

    Returns:
        Canonical lookup key for :func:`_label_map`.
    """
    return re.sub(r"\s+", " ", str(raw).strip()).lower()


@lru_cache(maxsize=1)
def _label_map() -> dict[str, tuple[str, str]]:
    """Build and cache ``normalised raw -> (canonical label, family)``.

    Returns:
        Mapping derived from ``config/labels.yaml``.

    Raises:
        SchemaError: If the labels config is malformed.
    """
    try:
        config = load_labels()
    except Exception as exc:  # noqa: BLE001
        raise SchemaError(f"failed loading labels config: {exc}") from exc
    aliases = config.get("aliases")
    if not isinstance(aliases, list) or not aliases:
        raise SchemaError("labels config: 'aliases' must be a non-empty list")
    mapping: dict[str, tuple[str, str]] = {}
    for entry in aliases:
        if not isinstance(entry, dict):
            raise SchemaError(f"labels alias entry is not a mapping: {entry!r}")
        raw = entry.get("raw")
        label = entry.get("label")
        family = entry.get("family")
        if not (isinstance(raw, str) and isinstance(label, str) and isinstance(family, str)):
            raise SchemaError(f"labels alias entry missing fields: {entry!r}")
        if family not in FAMILY_IDS:
            raise SchemaError(f"labels alias references unknown family {family!r}")
        key = _normalise_key(raw)
        mapping[key] = (label, family)
    return mapping


def reset_label_cache() -> None:
    """Clear the label-mapping cache (used by tests).

    Side effects:
        Empties the :func:`_label_map` LRU cache.
    """
    _label_map.cache_clear()


def normalise_label(raw: str) -> tuple[str, str]:
    """Map a single raw label string to ``(canonical_label, family)``.

    Args:
        raw: Raw label cell value.

    Returns:
        Tuple ``(canonical_label, family_id)``.

    Raises:
        UnknownLabelError: If ``raw`` is not present in ``config/labels.yaml``
            (after whitespace/case normalisation).
    """
    mapping = _label_map()
    key = _normalise_key(raw)
    if key not in mapping:
        raise UnknownLabelError(f"unknown raw label: {raw!r}")
    return mapping[key]


def normalise_label_series(series: pd.Series) -> pd.DataFrame:
    """Map a raw label Series to two columns: ``label`` and ``family``.

    Args:
        series: Raw label column from a loaded CSV.

    Returns:
        DataFrame with columns ``label`` (canonical, str) and ``family``
        (coarse family id, str). The index matches ``series``.

    Raises:
        UnknownLabelError: If any value is not mapped (the full set of
            offending values is reported).
    """
    mapping = _label_map()
    canonical_labels: list[str | None] = []
    families: list[str | None] = []
    unknown: set[str] = set()
    for value in series:
        key = _normalise_key(value)
        # Skip accidental header rows injected into the middle of the CSV
        if key == "label":
            canonical_labels.append(None)
            families.append(None)
            continue
            
        entry = mapping.get(key)
        if entry is None:
            unknown.add(str(value))
            canonical_labels.append("__unknown__")
            families.append("__unknown__")
        else:
            canonical_labels.append(entry[0])
            families.append(entry[1])
    if unknown:
        raise UnknownLabelError(
            f"unmapped raw labels ({len(unknown)}): {sorted(unknown)[:8]}"
        )
    return pd.DataFrame(
        {"label": canonical_labels, "family": families},
        index=series.index,
    )


# --------------------------------------------------------------------------- #
# One-shot row schema (used by loader + API)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class RowSchema:
    """Schema handle for a single CSV streamed from disk.

    Attributes:
        header_mapping: ``raw -> canonical`` mapping for this file.
        feature_columns: Numeric feature columns after dropping identifiers.
    """

    header_mapping: dict[str, str]
    feature_columns: tuple[str, ...]


def read_and_normalise_header(raw_headers: Iterable[str]) -> RowSchema:
    """Build a :class:`RowSchema` from a raw CSV header.

    Args:
        raw_headers: Header strings as emitted by :func:`pandas.read_csv`
            (with ``encoding="utf-8-sig"`` so the BOM is already stripped).

    Returns:
        A :class:`RowSchema` describing how to rename columns and which
        columns are model features.
    """
    mapping = canonical_headers(raw_headers)
    canonical_names = tuple(mapping.values())
    features = tuple(c for c in canonical_names if c not in IDENTIFIER_COLUMNS)
    return RowSchema(header_mapping=mapping, feature_columns=features)


def to_numeric_features(df: pd.DataFrame,
                        schema: RowSchema) -> pd.DataFrame:
    """Reduce a raw-renamed DataFrame to numeric features + ``label``/``family``.

    Args:
        df: DataFrame already renamed to canonical column names.
        schema: The :class:`RowSchema` produced for the file.

    Returns:
        A new DataFrame with ``feature_columns`` (float32), plus ``label``
        and ``family`` columns.

    Raises:
        SchemaError: If required columns are missing.
    """
    require_columns(df, (*schema.feature_columns, "label"), context="to_numeric_features")
    feature_df = df[list(schema.feature_columns)].copy()
    for column in schema.feature_columns:
        if feature_df[column].dtype != np.float32:
            feature_df[column] = pd.to_numeric(feature_df[column],
                                               errors="coerce").astype("float32")
    labelled = normalise_label_series(df["label"])
    return pd.concat([feature_df, labelled], axis=1)