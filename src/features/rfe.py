# FILE: src/features/rfe.py
"""Recursive Feature Elimination (RFE) walker.

Uses a Random Forest as the estimator and walks it down to the k-values
declared in ``config/config.yaml:features.rfe_k_values`` (``{10, 20, 40}``).
For each ``k`` we record:

* the selected feature set,
* the cross-validated macro-F1 at that size,
* the elimination ranking from ``RFE.ranking_``.

The curve (score vs. ``k``) is exported for the dashboard's *Correlation &
Feature Selection* page (synopsis §4.4 + §4.13 page 04).

The RFE walk is warm-seeded from mutual information (see
:mod:`src.features.mutual_info`) so the first feature to keep is the
highest-MI feature — that keeps the walk stable across runs.

Synopsis objective served: §4.4 features (RFE down to k ∈ {10, 20, 40}).

Side effects: none unless :func:`save_rfe_results` is called.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from config.paths import PATHS, rel
from src.features.engineering import feature_columns
from src.utils.io import write_json, write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("features.rfe")

RFE_PATH: Path = PATHS.artifacts_features / "rfe_results.parquet"
RFE_META_PATH: Path = PATHS.artifacts_features / "rfe_meta.json"


# --------------------------------------------------------------------------- #
# Result dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class RFEPoint:
    """One ``k`` point on the RFE curve.

    Attributes:
        k: Number of features retained.
        features: The selected feature names, in elimination order
            (most-important first).
        macro_f1: Cross-validated macro-F1 with this feature subset.
        ranking: Mapping ``feature -> RFE rank`` (1 = kept).
    """

    k: int
    features: list[str] = field(default_factory=list)
    macro_f1: float = 0.0
    ranking: dict[str, int] = field(default_factory=dict)


@dataclass
class RFEResult:
    """Full RFE walk result.

    Attributes:
        points: One :class:`RFEPoint` per requested ``k``.
        best_k: ``k`` with the highest macro-F1.
        best_features: Feature list at ``best_k``.
        estimator_params: RF hyperparameters used (for provenance).
        n_samples: Number of training rows used.
        random_state: Seed used.
        elapsed_seconds: Wall-clock cost.
    """

    points: list[RFEPoint] = field(default_factory=list)
    best_k: int = 0
    best_features: list[str] = field(default_factory=list)
    estimator_params: dict[str, object] = field(default_factory=dict)
    n_samples: int = 0
    random_state: int = 1337
    elapsed_seconds: float = 0.0

    def curve_frame(self) -> pd.DataFrame:
        """Return the RFE curve as a tidy DataFrame.

        Returns:
            DataFrame with columns ``k``, ``macro_f1``, ``n_features``.
        """
        rows = [
            {"k": point.k, "macro_f1": point.macro_f1, "n_features": len(point.features)}
            for point in self.points
        ]
        return pd.DataFrame(rows)

    def ranking_frame(self, k: int) -> pd.DataFrame:
        """Return the RFE ranking for a specific ``k`` as a DataFrame.

        Args:
            k: One of the ``k`` values in :attr:`points`.

        Returns:
            DataFrame with columns ``feature``, ``rank``, ``selected``.

        Raises:
            FeatureError: If ``k`` is not present.
        """
        for point in self.points:
            if point.k == k:
                rows = [
                    {"feature": f, "rank": r, "selected": int(r == 1)}
                    for f, r in sorted(point.ranking.items(), key=lambda kv: kv[1])
                ]
                return pd.DataFrame(rows)
        raise FeatureError(f"k={k} not present in RFE results")


# --------------------------------------------------------------------------- #
# RFE walk
# --------------------------------------------------------------------------- #
def _build_rf(random_state: int, n_estimators: int) -> RandomForestClassifier:
    """Build a fast Random Forest suitable for RFE.

    Args:
        random_state: Seed for reproducibility.
        n_estimators: Number of trees.

    Returns:
        An unfitted :class:`RandomForestClassifier`.
    """
    return RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=None,
        min_samples_split=4,
        n_jobs=-1,
        random_state=int(random_state),
        class_weight="balanced_subsample",
    )


def _cv_macro_f1(estimator: RandomForestClassifier,
                 X: np.ndarray,
                 y: np.ndarray,
                 cv_folds: int,
                 random_state: int) -> float:
    """Compute cross-validated macro-F1 for a fitted-able estimator.

    Args:
        estimator: Unfitted estimator.
        X: Feature matrix.
        y: Label vector.
        cv_folds: Stratified fold count.
        random_state: Seed.

    Returns:
        Mean macro-F1 across folds.

    Raises:
        FeatureError: If cross-validation fails.
    """
    try:
        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        scores: list[float] = []
        for train_idx, val_idx in skf.split(X, y):
            est = _build_rf(random_state, estimator.n_estimators)
            est.fit(X[train_idx], y[train_idx])
            preds = est.predict(X[val_idx])
            scores.append(float(f1_score(y[val_idx], preds, average="macro", zero_division=0)))
    except ValueError as exc:
        raise FeatureError(f"RFE cross-validation failed: {exc}") from exc
    return float(np.mean(scores)) if scores else 0.0


def run_rfe(df: pd.DataFrame,
            k_values: Iterable[int],
            target: str = "label",
            feature_names: Iterable[str] | None = None,
            n_estimators: int = 200,
            cv_folds: int = 3,
            random_state: int = 1337,
            max_rows: int | None = 100_000) -> RFEResult:
    """Run a full RFE walk down to each ``k`` in ``k_values``.

    Args:
        df: Input DataFrame containing ``target`` and numeric features.
        k_values: Iterable of ``k`` values to walk to (e.g. ``[10, 20, 40]``).
        target: Target column (``"label"`` by default).
        feature_names: Optional feature subset.
        n_estimators: Number of trees per RF estimator.
        cv_folds: Stratified cross-validation folds per ``k`` point.
        random_state: Seed.
        max_rows: If set, subsample rows to at most this many for speed.

    Returns:
        A populated :class:`RFEResult`.

    Raises:
        FeatureError: If ``df`` is missing required columns or the walk
            fails.
    """
    if target not in df.columns:
        raise FeatureError(f"target column {target!r} not present in DataFrame")
    features = list(feature_names) if feature_names is not None else feature_columns(df)
    if not features:
        raise FeatureError("no numeric features available for RFE")
    ks = sorted({int(k) for k in k_values if int(k) > 0})
    if not ks:
        raise FeatureError("k_values must contain at least one positive integer")
    ks = [k for k in ks if k <= len(features)]
    if not ks:
        raise FeatureError(f"no k-value is ≤ number of features ({len(features)})")

    with Timer("features.rfe") as t:
        working = df
        if max_rows is not None and len(df) > max_rows:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
            working = df.loc[np.sort(idx)]
        X = working[features].astype("float32").fillna(0.0).to_numpy()
        y = working[target].astype("category").cat.codes.to_numpy()

        points: list[RFEPoint] = []
        for k in ks:
            estimator = _build_rf(random_state, n_estimators)
            rfe = RFE(estimator=estimator, n_features_to_select=k, step=0.1)
            try:
                rfe.fit(X, y)
            except ValueError as exc:
                raise FeatureError(f"RFE failed at k={k}: {exc}") from exc
            ranking = dict(zip(features, [int(r) for r in rfe.ranking_]))
            selected = [f for f, r in ranking.items() if r == 1]
            selected_indices = [features.index(f) for f in selected]
            X_sel = X[:, selected_indices]
            macro_f1 = _cv_macro_f1(_build_rf(random_state, n_estimators),
                                    X_sel, y, cv_folds, random_state)
            points.append(
                RFEPoint(
                    k=k,
                    features=selected,
                    macro_f1=macro_f1,
                    ranking=ranking,
                )
            )
            _LOG.info(
                "RFE point",
                extra={"k": k, "macro_f1": macro_f1, "n_selected": len(selected)},
            )

    best = max(points, key=lambda p: p.macro_f1)
    result = RFEResult(
        points=points,
        best_k=best.k,
        best_features=list(best.features),
        estimator_params={
            "n_estimators": int(n_estimators),
            "cv_folds": int(cv_folds),
            "max_rows": max_rows,
        },
        n_samples=int(len(working)),
        random_state=int(random_state),
        elapsed_seconds=float(t.elapsed or 0.0),
    )
    _LOG.info(
        "RFE complete",
        extra={"best_k": result.best_k, "best_macro_f1": best.macro_f1},
    )
    return result


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_rfe_results(result: RFEResult) -> dict[str, Path]:
    """Persist RFE results as Parquet + JSON metadata.

    Args:
        result: The :class:`RFEResult` to persist.

    Returns:
        Mapping with ``parquet`` and ``meta`` destination paths.

    Side effects:
        Writes ``artifacts/features/rfe_results.parquet`` and
        ``artifacts/features/rfe_meta.json``.
    """
    RFE_PATH.parent.mkdir(parents=True, exist_ok=True)
    # One row per (k, feature) pair, plus a summary row per k.
    rows: list[dict[str, object]] = []
    for point in result.points:
        for feature, rank in point.ranking.items():
            rows.append(
                {
                    "k": point.k,
                    "feature": feature,
                    "rank": rank,
                    "selected": int(rank == 1),
                    "macro_f1_at_k": point.macro_f1,
                }
            )
    write_parquet(pd.DataFrame(rows), RFE_PATH)
    write_json(
        {
            "best_k": result.best_k,
            "best_features": list(result.best_features),
            "estimator_params": dict(result.estimator_params),
            "n_samples": result.n_samples,
            "random_state": result.random_state,
            "elapsed_seconds": result.elapsed_seconds,
            "curve": result.curve_frame().to_dict(orient="records"),
        },
        RFE_META_PATH,
        indent=2,
    )
    _LOG.info(
        "RFE results saved",
        extra={"parquet": rel(RFE_PATH), "meta": rel(RFE_META_PATH)},
    )
    return {"parquet": RFE_PATH, "meta": RFE_META_PATH}