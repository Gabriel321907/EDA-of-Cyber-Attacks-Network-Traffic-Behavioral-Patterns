# FILE: src/cleaning/constants.py
"""Constants for the cleaning stage.

Centralises every numeric threshold, column list and string sentinel that
the cleaning pipeline depends on. Any code in :mod:`src.cleaning` (or the
downstream `pipelines/02_clean.py`) that needs a threshold imports it from
here so that tightening a policy is a one-line change.

All values are duplicated (with provenance) from
``config/config.yaml:cleaning``. This module reads that config at import
time and freezes the resulting values as module-level constants — this
gives type-checkers literal types and lets other modules rely on
stability.

Synopsis objective served: §4.2 cleaning — explicit, documented thresholds.

Side effects: reads ``config/config.yaml`` once at import time.
"""

from __future__ import annotations

from typing import Final

from src.utils.io import load_config

_CFG = load_config()
_CLEAN_CFG = _CFG.get("cleaning", {}) if isinstance(_CFG, dict) else {}


# --------------------------------------------------------------------------- #
# Column policy
# --------------------------------------------------------------------------- #
# Columns the cleaner *drops* before any statistical step. These are either
# identifiers (leaky) or timestamps (used only for temporal EDA).
DROP_COLUMNS: Final[tuple[str, ...]] = tuple(
    c.strip().lower().replace(" ", "_")
    for c in _CLEAN_CFG.get(
        "drop_columns",
        ["Timestamp", "Flow ID", "Src IP", "Dst IP"],
    )
)

# Columns preserved but never used as features (used by EDA and by the
# temporal signature gallery).
NON_FEATURE_COLUMNS: Final[tuple[str, ...]] = tuple(
    c.strip().lower().replace(" ", "_")
    for c in _CLEAN_CFG.get(
        "non_feature_columns",
        ["Timestamp", "Flow ID", "Src IP", "Dst IP", "Dst Port"],
    )
)

# Stable target columns added by ingest; never features.
TARGET_COLUMNS: Final[tuple[str, ...]] = ("label", "family")


# --------------------------------------------------------------------------- #
# Sentinels and thresholds
# --------------------------------------------------------------------------- #
# Any string in this set is treated as +inf, -inf or NaN respectively when
# reading CSV (also handled in ``src/ingest/schema.py`` — this list is the
# single source of truth).
INF_TOKENS: Final[tuple[str, ...]] = tuple(
    _CLEAN_CFG.get("inf_tokens", ["Infinity", "-Infinity", "inf", "-inf"])
)
NAN_TOKENS: Final[tuple[str, ...]] = tuple(
    _CLEAN_CFG.get("nan_tokens", ["NaN", "nan", "NA", "N/A", ""])
)

# Near-constant column drop threshold.
VARIANCE_THRESHOLD: Final[float] = float(_CLEAN_CFG.get("variance_threshold", 1.0e-6))

# Default imputation strategy per family.
IMPUTE_STRATEGY: Final[str] = str(_CLEAN_CFG.get("impute_strategy", "median"))

# Scaler kind; only "standard" is currently implemented by cleaner.py.
SCALER_KIND: Final[str] = str(_CLEAN_CFG.get("scaler", "standard"))


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #
_OUTLIER_CFG = _CLEAN_CFG.get("outlier", {}) if isinstance(_CLEAN_CFG, dict) else {}
IQR_K: Final[float] = float(_OUTLIER_CFG.get("iqr_k", 3.0))
IFOREST_N_ESTIMATORS: Final[int] = int(
    _OUTLIER_CFG.get("isolation_forest", {}).get("n_estimators", 200)
)
IFOREST_CONTAMINATION: Final[float] = float(
    _OUTLIER_CFG.get("isolation_forest", {}).get("contamination", 0.02)
)
IFOREST_RANDOM_STATE: Final[int] = int(
    _OUTLIER_CFG.get("isolation_forest", {}).get("random_state", 1337)
)
OUTLIER_FLAG_ONLY: Final[bool] = bool(_OUTLIER_CFG.get("flag_only", True))


# --------------------------------------------------------------------------- #
# Class caps
# --------------------------------------------------------------------------- #
INGEST_CFG = _CFG.get("ingest", {}) if isinstance(_CFG, dict) else {}
PER_CLASS_CAP: Final[int] = int(INGEST_CFG.get("per_class_cap", 150_000))
PER_FILE_SAMPLE_CAP: Final[int | None] = (
    int(INGEST_CFG["per_file_sample_cap"]) if "per_file_sample_cap" in INGEST_CFG else None
)


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
RANDOM_STATE: Final[int] = int(_CFG.get("seed", {}).get("random_state", 1337))


# Sanity guards so a broken config fails loudly at import time.
assert VARIANCE_THRESHOLD >= 0.0, "variance_threshold must be non-negative"
assert IQR_K > 0.0, "iqr_k must be positive"
assert 0.0 < IFOREST_CONTAMINATION < 1.0, "isolation-forest contamination must be in (0,1)"
assert PER_CLASS_CAP > 0, "per_class_cap must be positive"