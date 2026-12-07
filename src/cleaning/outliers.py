# FILE: src/cleaning/outliers.py
"""Outlier flagging for CybersecurityEDA.

Computes two independent outlier indicators per row:

* **IQR flag** — one boolean per feature indicating whether the value is
  outside ``[Q1 - k*IQR, Q3 + k*IQR]``.
* **Isolation-Forest score** — an anomaly score in ``[-1, 0]`` per row
  (``sklearn`` convention: smaller = more anomalous).

Neither indicator deletes rows. The cleaning pipeline (``cleaner.py``)
concatenates both as additional columns:

* ``iqr_outlier_<feature>``: ``uint8`` (0/1) per numeric feature.
* ``iforest_score``: ``float32`` per row.

The flags are *features* consumed by the hybrid rule engine, they are not
model inputs for the classifier stages (which use the cleaned features).

Synopsis objective served: §4.2 cleaning — IQR + Isolation-Forest outlier
flags (flag, never delete).

Side effects: none unless the caller invokes :func:`fit_isolation_forest`
(which fits a model and returns it; no disk writes).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.cleaning.constants import (
    IFOREST_CONTAMINATION,
    IFOREST_N_ESTIMATORS,
    IFOREST_RANDOM_STATE,
    IQR_K,
)
from src.utils.logger import get_logger
from src.utils.validate import CleaningError

_LOG = get_logger("cleaning.outliers")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class OutlierResult:
    """Container for the outlier-flag outputs.

    Attributes:
        iqr_flags: One ``uint8`` column per feature, named
            ``iqr_outlier_<feature>``. Index matches the input DataFrame.
        iforest_scores: One ``float32`` Series named ``iforest_score`` with
            the same index as the input DataFrame.
        iqr_bounds: Per-feature ``(lo, hi)`` numeric bounds used for the IQR
            flags. ``None`` values indicate the feature was skipped (non-
            numeric or all-NaN).
        n_flagged_iqr: Number of rows flagged by at least one feature.
        n_flagged_iforest: Number of rows whose IF score fell below the
            contamination quantile.
    """

    iqr_flags: pd.DataFrame = field(default_factory=pd.DataFrame)
    iforest_scores: pd.Series = field(default_factory=lambda: pd.Series(dtype="float32"))
    iqr_bounds: dict[str, tuple[float, float] | None] = field(default_factory=dict)
    n_flagged_iqr: int = 0
    n_flagged_iforest: int = 0

    def as_report(self) -> dict[str, object]:
        """Return a JSON-serialisable summary of the result.

        Returns:
            Dict with counts, per-feature bounds and the sample size.
        """
        return {
            "n_flagged_iqr": int(self.n_flagged_iqr),
            "n_flagged_iforest": int(self.n_flagged_iforest),
            "n_rows": int(len(self.iforest_scores)),
            "iqr_bounds": {
                k: (list(v) if v is not None else None)
                for k, v in self.iqr_bounds.items()
            },
        }


# --------------------------------------------------------------------------- #
# IQR
# --------------------------------------------------------------------------- #
def _iqr_bounds(series: pd.Series, k: float) -> tuple[float, float] | None:
    """Compute ``(Q1 - k*IQR, Q3 + k*IQR)`` for one numeric Series.

    Args:
        series: Numeric Series (NaN values allowed).
        k: IQR multiplier.

    Returns:
        ``(lo, hi)`` or ``None`` if the series has fewer than 4 non-NaN
        values or zero IQR (constant).
    """
    valid = series.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 4:
        return None
    q1 = float(valid.quantile(0.25))
    q3 = float(valid.quantile(0.75))
    iqr = q3 - q1
    if not np.isfinite(iqr) or iqr <= 0.0:
        return None
    return (q1 - k * iqr, q3 + k * iqr)


def compute_iqr_flags(df: pd.DataFrame,
                      feature_columns: Iterable[str],
                      k: float = IQR_K) -> tuple[pd.DataFrame, dict[str, tuple[float, float] | None]]:
    """Compute per-feature IQR outlier flags.

    Args:
        df: Input DataFrame.
        feature_columns: Feature columns to check. Non-numeric columns are
            skipped.
        k: IQR multiplier (default from ``config/cleaning.outlier.iqr_k``).

    Returns:
        Tuple ``(flags_df, bounds)``. ``flags_df`` has one ``uint8`` column
        per feature, named ``iqr_outlier_<feature>``. ``bounds`` maps the
        original feature name to the ``(lo, hi)`` used, or ``None`` if the
        feature was skipped.
    """
    if not feature_columns:
        return pd.DataFrame(index=df.index), {}
    flags = pd.DataFrame(index=df.index)
    bounds: dict[str, tuple[float, float] | None] = {}
    for column in feature_columns:
        if column not in df.columns:
            continue
        if not np.issubdtype(df[column].dtype, np.number):
            bounds[column] = None
            continue
        bounds_ = _iqr_bounds(df[column], k)
        bounds[column] = bounds_
        if bounds_ is None:
            flags[f"iqr_outlier_{column}"] = np.zeros(len(df), dtype="uint8")
            continue
        lo, hi = bounds_
        values = df[column].to_numpy(dtype="float64", copy=False)
        with np.errstate(invalid="ignore"):
            mask = (values < lo) | (values > hi)
        # Treat NaN as *not* an outlier for the IQR flag (they are imputed
        # later).
        mask &= np.isfinite(values)
        flags[f"iqr_outlier_{column}"] = mask.astype("uint8")
    return flags, bounds


# --------------------------------------------------------------------------- #
# Isolation Forest
# --------------------------------------------------------------------------- #
def _prepare_matrix(df: pd.DataFrame, feature_columns: list[str]) -> np.ndarray:
    """Materialise ``df[feature_columns]`` as a finite float32 matrix.

    Args:
        df: Input DataFrame.
        feature_columns: Features to include.

    Returns:
        A ``(n_rows, n_features)`` ``float32`` matrix with NaN/±inf replaced
        by column medians (a pragmatic finite fill for IF only — the
        cleaner applies the real imputation downstream).

    Raises:
        CleaningError: If no numeric features are available.
    """
    cols = [c for c in feature_columns if c in df.columns and np.issubdtype(df[c].dtype, np.number)]
    if not cols:
        raise CleaningError("no numeric features available for isolation forest")
    matrix = df[cols].replace([np.inf, -np.inf], np.nan).astype("float32")
    medians = matrix.median(numeric_only=True)
    matrix = matrix.fillna(medians).fillna(0.0)
    return matrix.to_numpy(dtype="float32", copy=True)


def fit_isolation_forest(df: pd.DataFrame,
                         feature_columns: Iterable[str],
                         n_estimators: int = IFOREST_N_ESTIMATORS,
                         contamination: float = IFOREST_CONTAMINATION,
                         random_state: int = IFOREST_RANDOM_STATE) -> tuple[IsolationForest, np.ndarray]:
    """Fit an Isolation Forest on ``df[feature_columns]``.

    Args:
        df: Input DataFrame.
        feature_columns: Feature columns to train on.
        n_estimators: Forest size.
        contamination: Expected fraction of anomalies (used for thresholding).
        random_state: Seed for reproducibility.

    Returns:
        Tuple ``(model, decision_scores)`` where ``decision_scores`` are the
        IF ``decision_function`` outputs (higher = more normal).

    Raises:
        CleaningError: If the matrix cannot be prepared or the model fails.
    """
    matrix = _prepare_matrix(df, list(feature_columns))
    try:
        model = IsolationForest(
            n_estimators=int(n_estimators),
            contamination=float(contamination),
            random_state=int(random_state),
            n_jobs=-1,
            warm_start=False,
        )
        model.fit(matrix)
        scores = model.decision_function(matrix).astype("float32")
    except Exception as exc:  # noqa: BLE001
        raise CleaningError(f"isolation forest failed: {exc}") from exc
    _LOG.info(
        "isolation forest fitted",
        extra={"n_rows": matrix.shape[0], "n_features": matrix.shape[1]},
    )
    return model, scores


def score_isolation_forest(model: IsolationForest, df: pd.DataFrame,
                           feature_columns: Iterable[str]) -> np.ndarray:
    """Score a DataFrame with a previously fitted Isolation Forest.

    Args:
        model: Fitted :class:`IsolationForest`.
        df: DataFrame to score.
        feature_columns: Features used at training time.

    Returns:
        Decision scores as ``float32`` (higher = more normal).

    Raises:
        CleaningError: If the matrix cannot be prepared.
    """
    matrix = _prepare_matrix(df, list(feature_columns))
    try:
        return model.decision_function(matrix).astype("float32")
    except Exception as exc:  # noqa: BLE001
        raise CleaningError(f"isolation forest scoring failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def compute_outliers(df: pd.DataFrame,
                     feature_columns: Iterable[str],
                     n_estimators: int = IFOREST_N_ESTIMATORS,
                     contamination: float = IFOREST_CONTAMINATION,
                     random_state: int = IFOREST_RANDOM_STATE,
                     k: float = IQR_K) -> OutlierResult:
    """Compute both IQR and Isolation-Forest outlier flags for ``df``.

    Args:
        df: Input DataFrame.
        feature_columns: Feature columns to score.
        n_estimators: IF forest size.
        contamination: IF contamination parameter.
        random_state: IF seed.
        k: IQR multiplier.

    Returns:
        A populated :class:`OutlierResult`. The flags never drop rows.

    Raises:
        CleaningError: If the IF fit fails or no numeric features exist.
    """
    features = list(feature_columns)
    iqr_flags, bounds = compute_iqr_flags(df, features, k=k)
    model, scores = fit_isolation_forest(
        df,
        features,
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state,
    )
    iforest_series = pd.Series(scores, index=df.index, name="iforest_score", dtype="float32")
    threshold = float(np.quantile(scores, contamination))
    n_flagged_iforest = int((scores <= threshold).sum())
    n_flagged_iqr = int(iqr_flags.any(axis=1).sum()) if not iqr_flags.empty else 0
    _LOG.info(
        "outlier flags computed",
        extra={
            "n_rows": len(df),
            "n_flagged_iqr": n_flagged_iqr,
            "n_flagged_iforest": n_flagged_iforest,
        },
    )
    return OutlierResult(
        iqr_flags=iqr_flags,
        iforest_scores=iforest_series,
        iqr_bounds=bounds,
        n_flagged_iqr=n_flagged_iqr,
        n_flagged_iforest=n_flagged_iforest,
    )