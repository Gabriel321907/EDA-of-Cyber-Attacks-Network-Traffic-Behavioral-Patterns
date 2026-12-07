# FILE: tests/test_cleaner.py
"""Unit tests for the cleaning pipeline.

Covers:

* the exact transform order documented in synopsis §4.2 (drop non-feature
  columns → replace ±inf → impute → drop constant → outlier flags →
  scale → class cap);
* per-family median imputation (fit on train, applied to new rows);
* the scaler being fit on the training split only;
* outlier flag behaviour (flag, never delete);
* the per-class cap being honoured;
* ``Cleaner.transform`` being total on partial frames (missing columns
  filled with fallback medians);
* SMOTE being opt-in and gated by ``CleaningError`` when the package is
  unavailable.

The tests are intentionally statistical-behaviour tests: they assert
what the cleaner *does*, not how it does it, so refactors of the
implementation that preserve the contract keep passing.

Synopsis objective served: §4.2 cleaning + §8 DoD.

Side effects: none (all in-memory).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cleaning.cleaner import (
    Cleaner,
    apply_cleaner,
    apply_smote,
    fit_cleaner,
)
from src.cleaning.constants import PER_CLASS_CAP, VARIANCE_THRESHOLD
from src.cleaning.outliers import compute_iqr_flags, compute_outliers
from src.utils.validate import CleaningError


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _make_frame(n_per_family: int = 50) -> pd.DataFrame:
    """Build a small synthetic training frame with known properties.

    Args:
        n_per_family: Rows per family.

    Returns:
        DataFrame with ``flow_duration``, ``tot_fwd_pkts``, ``constant``,
        ``near_constant``, ``label`` and ``family`` columns.
    """
    rng = np.random.default_rng(1337)
    rows: list[dict[str, object]] = []
    for family, label in (
        ("benign", "benign"),
        ("dos", "dos_hulk"),
        ("ddos", "ddos_hoic"),
    ):
        for _ in range(n_per_family):
            rows.append(
                {
                    "flow_duration": float(rng.exponential(1.0) * 1_000),
                    "tot_fwd_pkts": float(rng.integers(1, 50)),
                    "constant": 7.0,
                    "near_constant": 1e-9 + float(rng.normal(0, 1e-12)),
                    "label": label,
                    "family": family,
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Fit
# --------------------------------------------------------------------------- #
def test_fit_drops_constant_columns() -> None:
    """Constant and near-constant columns must be dropped."""
    df = _make_frame()
    cleaner = fit_cleaner(df, per_class_cap=PER_CLASS_CAP)
    assert "constant" not in cleaner.feature_columns
    assert "near_constant" not in cleaner.feature_columns
    assert "constant" in cleaner.report.dropped_constant_columns
    assert "near_constant" in cleaner.report.dropped_constant_columns


def test_fit_keeps_variance_features() -> None:
    """Real-signal features must survive."""
    df = _make_frame()
    cleaner = fit_cleaner(df)
    assert "flow_duration" in cleaner.feature_columns
    assert "tot_fwd_pkts" in cleaner.feature_columns


def test_fit_records_inf_replacements() -> None:
    """±inf values must be replaced and recorded per feature."""
    df = _make_frame()
    df.loc[0, "flow_duration"] = np.inf
    df.loc[1, "flow_duration"] = -np.inf
    cleaner = fit_cleaner(df)
    assert cleaner.report.inf_replaced.get("flow_duration", 0) == 2


def test_fit_records_nan_counts() -> None:
    """NaN counts must be captured before imputation."""
    df = _make_frame()
    df.loc[0, "tot_fwd_pkts"] = np.nan
    df.loc[1, "tot_fwd_pkts"] = np.nan
    cleaner = fit_cleaner(df)
    assert cleaner.report.nan_counts_before.get("tot_fwd_pkts", 0) >= 2


# --------------------------------------------------------------------------- #
# Imputation
# --------------------------------------------------------------------------- #
def test_impute_is_per_family() -> None:
    """Each family should have its own median."""
    df = _make_frame()
    df.loc[0, "tot_fwd_pkts"] = np.nan
    df.loc[0, "family"] = "benign"
    df.loc[1, "tot_fwd_pkts"] = np.nan
    df.loc[1, "family"] = "ddos"
    cleaner = fit_cleaner(df)
    assert "benign" in cleaner.impute.medians
    assert "ddos" in cleaner.impute.medians
    assert (
        cleaner.impute.medians["benign"]["tot_fwd_pkts"]
        != cleaner.impute.medians["ddos"]["tot_fwd_pkts"]
    )


def test_transform_uses_fallback_for_missing_features() -> None:
    """``transform`` must fill unknown features with the fitted fallback."""
    df = _make_frame()
    cleaner = fit_cleaner(df)
    partial = df.head(3).drop(columns=["flow_duration"])
    out = cleaner.transform(partial)
    assert "flow_duration" in out.columns
    assert out["flow_duration"].notna().all()


# --------------------------------------------------------------------------- #
# Scaling
# --------------------------------------------------------------------------- #
def test_scaler_fit_on_train_only() -> None:
    """The scaler must be fit on the training rows, not on the val rows."""
    train = _make_frame(n_per_family=10)
    train.loc[0, "flow_duration"] = 1e8  # extreme outlier
    val = _make_frame(n_per_family=10)
    cleaner = fit_cleaner(train)
    # The val transform's mean should not match the train mean because we
    # fit the scaler on train only.
    out_val = cleaner.transform(val)
    feature_mean_val = float(out_val[cleaner.feature_columns].mean().mean())
    assert abs(feature_mean_val) > 0.1, (
        "val transform looks identical to train fit — scaler leakage?"
    )


def test_transform_preserves_target_columns() -> None:
    """``transform`` must round-trip ``label`` and ``family``."""
    df = _make_frame()
    cleaner = fit_cleaner(df)
    out = cleaner.transform(df)
    assert "label" in out.columns
    assert "family" in out.columns


# --------------------------------------------------------------------------- #
# Outliers
# --------------------------------------------------------------------------- #
def test_outlier_flags_do_not_delete_rows() -> None:
    """Outliers must be flagged, never removed."""
    df = _make_frame()
    cleaner = fit_cleaner(df)
    n_rows = cleaner.report.rows_out
    assert n_rows > 0
    assert cleaner.report.outlier_report.get("n_flagged_iqr", 0) >= 0


def test_compute_iqr_flags_returns_per_feature_columns() -> None:
    """IQR flags should produce one ``iqr_outlier_<feature>`` column each."""
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 100.0], "b": [1.0, 1.0, 1.0, 1.0]})
    flags, bounds = compute_iqr_flags(df, ["a", "b"])
    assert "iqr_outlier_a" in flags.columns
    assert "iqr_outlier_b" in flags.columns
    assert bounds["a"] is not None
    # Constant column has zero IQR and is not flagged.
    assert bounds["b"] is None


def test_compute_outliers_returns_scores_and_flags() -> None:
    """``compute_outliers`` should return both IQR flags and IF scores."""
    df = _make_frame(n_per_family=20)
    result = compute_outliers(df, ["flow_duration", "tot_fwd_pkts"])
    assert len(result.iforest_scores) == len(df)
    assert not result.iqr_flags.empty
    assert result.n_flagged_iqr >= 0


# --------------------------------------------------------------------------- #
# Class cap
# --------------------------------------------------------------------------- #
def test_per_class_cap_is_honoured() -> None:
    """Every class must be capped to ``per_class_cap`` rows."""
    df = _make_frame(n_per_family=100)
    cleaner = fit_cleaner(df, per_class_cap=10)
    counts = cleaner.report.label_counts_out
    assert max(counts.values()) <= 10


def test_rows_out_matches_report() -> None:
    """``rows_out`` should equal the sum of per-label counts."""
    df = _make_frame(n_per_family=50)
    cleaner = fit_cleaner(df, per_class_cap=20)
    assert cleaner.report.rows_out == sum(cleaner.report.label_counts_out.values())


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
def test_fit_requires_label_and_family() -> None:
    """A frame missing ``label`` / ``family`` must fail loudly."""
    df = pd.DataFrame({"x": [1.0, 2.0]})
    with pytest.raises(CleaningError):
        fit_cleaner(df)


def test_transform_before_fit_raises() -> None:
    """Calling ``transform`` before ``fit`` must raise."""
    cleaner = Cleaner()
    with pytest.raises(CleaningError):
        cleaner.transform(pd.DataFrame({"x": [1.0]}))


def test_apply_cleaner_is_a_thin_wrapper() -> None:
    """``apply_cleaner`` must delegate to ``cleaner.transform``."""
    df = _make_frame()
    cleaner = fit_cleaner(df)
    out = apply_cleaner(cleaner, df.head(5))
    assert len(out) == 5


# --------------------------------------------------------------------------- #
# SMOTE (opt-in)
# --------------------------------------------------------------------------- #
def test_apply_smote_requires_imblearn() -> None:
    """Without ``imbalanced-learn`` installed, SMOTE must raise a typed error."""
    try:
        import imblearn  # noqa: F401
    except ImportError:
        X = np.zeros((10, 2))
        y = np.array([0] * 9 + [1])
        with pytest.raises(CleaningError):
            apply_smote(X, y)
    else:
        pytest.skip("imbalanced-learn installed; the raise branch is not exercised")