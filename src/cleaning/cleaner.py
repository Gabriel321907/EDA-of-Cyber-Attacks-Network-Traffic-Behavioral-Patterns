# FILE: src/cleaning/cleaner.py
"""Canonical cleaning pipeline for CybersecurityEDA.

The cleaner implements the exact ordered sequence from synopsis §4.2:

1. Drop non-feature columns (``timestamp``, ``flow_id``, ``src_ip``, ``dst_ip``).
2. Replace ±inf with NaN and record counts.
3. Median-impute per family (fit on the train split only, then applied to
   train and test).
4. Drop constant and near-constant columns (variance < ``VARIANCE_THRESHOLD``).
5. Compute IQR + Isolation-Forest outlier flags (never delete rows).
6. Fit StandardScaler on the train split only; return a transform callable.
7. Stratified subsample to ≤ ``PER_CLASS_CAP`` rows per canonical label.

Synopsis objective served: §4.2 cleaning (all steps).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.cleaning.constants import (
    DROP_COLUMNS,
    IMPUTE_STRATEGY,
    PER_CLASS_CAP,
    RANDOM_STATE,
    SCALER_KIND,
    TARGET_COLUMNS,
    VARIANCE_THRESHOLD,
)
from src.cleaning.outliers import OutlierResult, compute_outliers
from src.utils.logger import get_logger
from src.utils.validate import CleaningError

_LOG = get_logger("cleaning.cleaner")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class ImputeStats:
    """Per-family per-feature imputation table."""

    medians: dict[str, dict[str, float]] = field(default_factory=dict)
    fallback: dict[str, float] = field(default_factory=dict)


@dataclass
class CleanReport:
    """Structured record of everything the cleaner did."""

    rows_in: int = 0
    rows_out: int = 0
    rows_subsampled_dropped: int = 0
    dropped_columns: list[str] = field(default_factory=list)
    dropped_constant_columns: list[str] = field(default_factory=list)
    inf_replaced: dict[str, int] = field(default_factory=dict)
    nan_counts_before: dict[str, int] = field(default_factory=dict)
    outlier_report: dict[str, object] = field(default_factory=dict)
    family_counts_in: dict[str, int] = field(default_factory=dict)
    family_counts_out: dict[str, int] = field(default_factory=dict)
    label_counts_out: dict[str, int] = field(default_factory=dict)
    feature_columns: list[str] = field(default_factory=list)
    scaler_kind: str = SCALER_KIND
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report."""
        return {
            "rows_in": self.rows_in,
            "rows_out": self.rows_out,
            "rows_subsampled_dropped": self.rows_subsampled_dropped,
            "dropped_columns": list(self.dropped_columns),
            "dropped_constant_columns": list(self.dropped_constant_columns),
            "inf_replaced": dict(self.inf_replaced),
            "nan_counts_before": dict(self.nan_counts_before),
            "outlier_report": dict(self.outlier_report),
            "family_counts_in": dict(self.family_counts_in),
            "family_counts_out": dict(self.family_counts_out),
            "label_counts_out": dict(self.label_counts_out),
            "feature_columns": list(self.feature_columns),
            "scaler_kind": self.scaler_kind,
            "generated_at": self.generated_at,
        }


# --------------------------------------------------------------------------- #
# Cleaner
# --------------------------------------------------------------------------- #
class Cleaner:
    """Fitted cleaning transformer."""

    def __init__(self) -> None:
        self.feature_columns: list[str] = []
        self.scaler: StandardScaler | None = None
        self.impute: ImputeStats = ImputeStats()
        self.outlier_model: object | None = None
        self.report: CleanReport = CleanReport()
        self._fitted: bool = False

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self,
            df: pd.DataFrame,
            random_state: int = RANDOM_STATE,
            per_class_cap: int = PER_CLASS_CAP) -> "Cleaner":
        """Fit the cleaner on a training DataFrame."""
        self.report = CleanReport(rows_in=int(len(df)))
        if not {"label", "family"}.issubset(df.columns):
            raise CleaningError("input must contain 'label' and 'family' columns")

        working = df.copy()
        self.report.family_counts_in = (
            working["family"].value_counts().astype(int).to_dict()
        )

        # --- 1. drop non-feature columns --------------------------------- #
        drop_present = [c for c in DROP_COLUMNS if c in working.columns]
        working = working.drop(columns=drop_present, errors="ignore")
        self.report.dropped_columns = drop_present

        # --- Identify numeric feature columns ---------------------------- #
        target_set = set(TARGET_COLUMNS)
        candidate_features = [
            c
            for c in working.columns
            if c not in target_set and pd.api.types.is_numeric_dtype(working[c])
        ]

        # --- 2. replace ±inf -------------------------------------------- #
        working, inf_counts = self._replace_inf(working, candidate_features)
        self.report.inf_replaced = inf_counts

        # --- 3. median imputation per family ---------------------------- #
        self.report.nan_counts_before = {
            c: int(working[c].isna().sum()) for c in candidate_features
        }
        self.impute = self._fit_impute(working, candidate_features)
        working = self._apply_impute(working, candidate_features)

        # --- 4. drop constant / near-constant --------------------------- #
        survivors: list[str] = []
        dropped_constant: list[str] = []
        for column in candidate_features:
            values = working[column].to_numpy(dtype="float64", copy=False)
            if values.size == 0:
                dropped_constant.append(column)
                continue
            variance = float(np.nanvar(values))
            if not np.isfinite(variance) or variance < VARIANCE_THRESHOLD:
                dropped_constant.append(column)
            else:
                survivors.append(column)
        self.report.dropped_constant_columns = dropped_constant
        working = working[survivors + list(TARGET_COLUMNS)]

        # --- 5. outlier flags (kept separate from features) ------------- #
        try:
            outlier_result: OutlierResult = compute_outliers(
                working, survivors, random_state=random_state,
            )
        except CleaningError as exc:
            _LOG.warning("outlier computation failed", extra={"error": str(exc)})
            outlier_result = OutlierResult()
        
        # FIX: Do not try to boolean-evaluate a pandas Series
        self.outlier_model = None
        self.report.outlier_report = outlier_result.as_report()

        # --- 6. scaler (fit on train only) ------------------------------ #
        if SCALER_KIND != "standard":
            raise CleaningError(f"unsupported scaler kind: {SCALER_KIND}")
        self.scaler = StandardScaler()
        self.scaler.fit(working[survivors].to_numpy(dtype="float64", copy=False))

        # --- 7. stratified subsample to per_class_cap ------------------- #
        working, dropped = self._stratified_cap(working, per_class_cap, random_state)

        self.feature_columns = survivors
        self.report.rows_out = int(len(working))
        self.report.rows_subsampled_dropped = int(dropped)
        self.report.family_counts_out = (
            working["family"].value_counts().astype(int).to_dict()
        )
        self.report.label_counts_out = (
            working["label"].value_counts().astype(int).to_dict()
        )
        self.report.feature_columns = list(survivors)
        self._fitted = True
        _LOG.info(
            "cleaner fitted",
            extra={
                "rows_in": self.report.rows_in,
                "rows_out": self.report.rows_out,
                "n_features": len(survivors),
            },
        )
        return self

    # ------------------------------------------------------------------ #
    # transform
    # ------------------------------------------------------------------ #
    def transform(self, df: pd.DataFrame,
                  scale: bool = True) -> pd.DataFrame:
        """Apply the fitted transform to new rows."""
        if not self._fitted:
            raise CleaningError("cleaner is not fitted")
        working = df.copy()

        # Add any missing feature column so the transform is total.
        for column in self.feature_columns:
            if column not in working.columns:
                fallback = self.impute.fallback.get(column, 0.0)
                working[column] = fallback

        # Coerce ±inf.
        for column in self.feature_columns:
            values = working[column].to_numpy(dtype="float64", copy=False)
            if np.isinf(values).any():
                working[column] = working[column].replace(
                    [np.inf, -np.inf], np.nan
                )

        # Per-family impute.
        if "family" in working.columns:
            working = self._apply_impute(working, self.feature_columns)
        else:
            for column in self.feature_columns:
                working[column] = working[column].fillna(
                    self.impute.fallback.get(column, 0.0)
                )

        # Feature matrix (retain order).
        matrix = working[self.feature_columns].to_numpy(dtype="float64", copy=False)
        if scale and self.scaler is not None:
            matrix = self.scaler.transform(matrix)
        features = pd.DataFrame(matrix, index=working.index, columns=self.feature_columns)

        # Reattach targets if present.
        tail_columns = [c for c in TARGET_COLUMNS if c in working.columns]
        if tail_columns:
            return pd.concat([features, working[tail_columns]], axis=1)
        return features

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _replace_inf(df: pd.DataFrame, features: Iterable[str]) -> tuple[pd.DataFrame, dict[str, int]]:
        """Replace ±inf with NaN, returning counts."""
        out = df.copy()
        counts: dict[str, int] = {}
        for column in features:
            values = out[column].to_numpy(dtype="float64", copy=False)
            mask = np.isinf(values)
            n = int(mask.sum())
            if n:
                out[column] = out[column].replace([np.inf, -np.inf], np.nan)
                counts[column] = n
        return out, counts

    @staticmethod
    def _fit_impute(df: pd.DataFrame, features: Iterable[str]) -> ImputeStats:
        """Fit the per-family median imputation table."""
        stats = ImputeStats()
        features_list = list(features)
        overall = df[features_list].median(numeric_only=True)
        stats.fallback = {
            column: float(value) if pd.notna(value) else 0.0
            for column, value in overall.items()
        }
        if "family" not in df.columns:
            stats.medians = {"__all__": dict(stats.fallback)}
            return stats
        for family, group in df.groupby("family", sort=False):
            medians = group[features_list].median(numeric_only=True)
            stats.medians[str(family)] = {
                column: float(value) if pd.notna(value) else stats.fallback[column]
                for column, value in medians.items()
            }
        return stats

    def _apply_impute(self, df: pd.DataFrame, features: Iterable[str]) -> pd.DataFrame:
        """Apply the fitted per-family median imputation."""
        out = df.copy()
        features_list = list(features)
        if "family" in out.columns:
            for family, group_idx in out.groupby("family").groups.items():
                medians = self.impute.medians.get(
                    str(family), self.impute.fallback
                )
                idx = group_idx
                for column in features_list:
                    out.loc[idx, column] = out.loc[idx, column].fillna(
                        medians.get(column, self.impute.fallback.get(column, 0.0))
                    )
            # Rows whose family is NaN: fall back to overall.
            nan_family_mask = out["family"].isna()
            if nan_family_mask.any():
                for column in features_list:
                    out.loc[nan_family_mask, column] = out.loc[
                        nan_family_mask, column
                    ].fillna(self.impute.fallback.get(column, 0.0))
        for column in features_list:
            out[column] = out[column].fillna(self.impute.fallback.get(column, 0.0))
        return out

    @staticmethod
    def _stratified_cap(df: pd.DataFrame,
                        per_class_cap: int,
                        random_state: int) -> tuple[pd.DataFrame, int]:
        """Stratified subsample on ``label`` to ``per_class_cap`` rows each."""
        rng = np.random.default_rng(random_state)
        keep_idx: list[np.ndarray] = []
        for label, group in df.groupby("label", sort=False):
            indices = group.index.to_numpy()
            if len(indices) > per_class_cap:
                chosen = rng.choice(indices, size=per_class_cap, replace=False)
                keep_idx.append(np.sort(chosen))
            else:
                keep_idx.append(indices)
        if not keep_idx:
            return df.iloc[0:0], len(df)
        concatenated = np.concatenate(keep_idx)
        capped = df.loc[concatenated]
        dropped = int(len(df) - len(capped))
        return capped, dropped


# --------------------------------------------------------------------------- #
# Module-level helpers
# --------------------------------------------------------------------------- #
def fit_cleaner(df: pd.DataFrame,
                random_state: int = RANDOM_STATE,
                per_class_cap: int = PER_CLASS_CAP) -> Cleaner:
    """Convenience function: fit and return a :class:`Cleaner`."""
    return Cleaner().fit(df, random_state=random_state, per_class_cap=per_class_cap)


def apply_cleaner(cleaner: Cleaner, df: pd.DataFrame,
                  scale: bool = True) -> pd.DataFrame:
    """Convenience function: apply a fitted cleaner to ``df``."""
    return cleaner.transform(df, scale=scale)


def save_cleaner_state(cleaner: Cleaner, path: Path) -> None:
    """Persist a fitted cleaner to disk via joblib."""
    if not cleaner._fitted:
        raise CleaningError("cannot save unfitted cleaner")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        joblib.dump(cleaner, path)
    except Exception as exc:  # noqa: BLE001
        raise CleaningError(f"failed saving cleaner: {exc}") from exc


def load_cleaner_state(path: Path) -> Cleaner:
    """Load a fitted cleaner from disk."""
    if not path.exists():
        raise CleaningError(f"cleaner state not found: {path}")
    try:
        obj = joblib.load(path)
    except Exception as exc:  # noqa: BLE001
        raise CleaningError(f"failed loading cleaner: {exc}") from exc
    if not isinstance(obj, Cleaner):
        raise CleaningError(f"unexpected object in {path}: {type(obj).__name__}")
    return obj


def apply_smote(X: np.ndarray,
                y: np.ndarray,
                random_state: int = RANDOM_STATE,
                k_neighbors: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Opt-in SMOTE oversampling."""
    try:
        from imblearn.over_sampling import SMOTE  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover
        raise CleaningError(
            "imbalanced-learn is not installed; add it to requirements.txt"
        ) from exc
    try:
        sampler = SMOTE(random_state=random_state, k_neighbors=k_neighbors)
        return sampler.fit_resample(X, y)
    except ValueError as exc:
        raise CleaningError(f"SMOTE failed: {exc}") from exc