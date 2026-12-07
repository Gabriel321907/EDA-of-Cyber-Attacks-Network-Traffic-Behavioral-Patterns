# FILE: src/features/selection.py
"""Freeze the final feature set.

Combines:

* mutual-information ranking (:mod:`src.features.mutual_info`),
* RFE walk (:mod:`src.features.rfe`),
* a **Spearman redundancy check** — refuses to emit a set with any pair of
  features whose absolute Spearman correlation exceeds
  ``config/config.yaml:features.spearman_redundancy_threshold`` (0.95).

The frozen set is written to ``artifacts/features/selected.json`` and is the
single source of truth downstream: the ANN, deep model, and NLP vectorizer
all consume this feature list. Re-running the selection overwrites the file
atomically.

Redundancy resolution: when two features exceed the threshold, we drop the
one with the *lower* mutual-information score, so we keep the more
informative feature and drop the redundant one.

Synopsis objective served: §4.4 features (selection, redundancy guard) +
user requirement "advanced features".

Side effects: writes ``artifacts/features/selected.json`` and
``artifacts/features/selection_report.json``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.features.engineering import feature_columns
from src.features.mutual_info import MIRanking
from src.features.rfe import RFEResult
from src.utils.io import write_json, read_json
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("features.selection")

SELECTED_PATH: Path = PATHS.artifacts_features / "selected.json"
SELECTION_REPORT_PATH: Path = PATHS.artifacts_features / "selection_report.json"


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class RedundancyPair:
    """A pair of features whose |Spearman| exceeded the threshold.

    Attributes:
        feature_a: First feature name.
        feature_b: Second feature name.
        spearman: Absolute Spearman correlation.
        dropped: Which feature was dropped (``feature_a`` or ``feature_b``).
    """

    feature_a: str
    feature_b: str
    spearman: float
    dropped: str


@dataclass
class SelectionResult:
    """Final frozen feature set + provenance.

    Attributes:
        selected: Ordered list of feature names to keep.
        dropped_redundant: Pairs of features whose |Spearman| exceeded the
            threshold, with the dropped member recorded.
        mi_top_k: The MI ranking size used as an input.
        rfe_k: The RFE ``k`` whose features were used as an input.
        spearman_threshold: The redundancy threshold applied.
        n_rows: Number of rows used for the Spearman calculation.
        generated_at: ISO-8601 timestamp.
        elapsed_seconds: Wall-clock cost.
    """

    selected: list[str] = field(default_factory=list)
    dropped_redundant: list[RedundancyPair] = field(default_factory=list)
    mi_top_k: int = 0
    rfe_k: int = 0
    spearman_threshold: float = 0.95
    n_rows: int = 0
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    elapsed_seconds: float = 0.0

    def as_payload(self) -> dict[str, object]:
        """Return a JSON-serialisable payload of the selection.

        Returns:
            Dict with the frozen set and provenance.
        """
        return {
            "selected": list(self.selected),
            "dropped_redundant": [asdict(p) for p in self.dropped_redundant],
            "mi_top_k": int(self.mi_top_k),
            "rfe_k": int(self.rfe_k),
            "spearman_threshold": float(self.spearman_threshold),
            "n_rows": int(self.n_rows),
            "generated_at": self.generated_at,
            "elapsed_seconds": self.elapsed_seconds,
            "n_features": len(self.selected),
        }


# --------------------------------------------------------------------------- #
# Spearman pruning
# --------------------------------------------------------------------------- #
def _spearman_matrix(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Return the Spearman correlation matrix for ``features``.

    Args:
        df: Input DataFrame.
        features: Feature names (already filtered to ``df.columns``).

    Returns:
        Square DataFrame of Spearman correlations. NaN entries (constant
        features) are set to 0.0.

    Raises:
        FeatureError: If the matrix cannot be computed.
    """
    if not features:
        return pd.DataFrame()
    try:
        corr = df[features].astype("float64").corr(method="spearman")
    except Exception as exc:  # noqa: BLE001
        raise FeatureError(f"failed computing Spearman: {exc}") from exc
    return corr.fillna(0.0)


def _drop_redundant(corr: pd.DataFrame,
                    mi_scores: dict[str, float],
                    threshold: float) -> tuple[list[str], list[RedundancyPair]]:
    """Drop features whose |Spearman| exceeds ``threshold``.

    Args:
        corr: Spearman correlation matrix.
        mi_scores: Mapping ``feature -> MI score`` used to break ties
            (higher MI wins).
        threshold: Absolute correlation threshold.

    Returns:
        Tuple ``(kept_features, dropped_pairs)``. ``dropped_pairs`` records
        every pruning decision.
    """
    if corr.empty:
        return [], []
    features = list(corr.columns)
    kept: list[str] = []
    dropped: set[str] = set()
    pairs: list[RedundancyPair] = []
    # Greedy pass: iterate features in MI-descending order.
    for feature in sorted(features, key=lambda f: -mi_scores.get(f, 0.0)):
        if feature in dropped:
            continue
        conflict: str | None = None
        max_corr: float = 0.0
        for other in kept:
            value = float(corr.loc[feature, other])
            if abs(value) >= threshold and abs(value) > max_corr:
                conflict = other
                max_corr = value
        if conflict is None:
            kept.append(feature)
        else:
            # Redundant with an already-kept feature; we drop the *lower*
            # MI one. By construction, `kept` is iterated in MI-descending
            # order, so `feature` has lower or equal MI than `conflict`.
            dropped.add(feature)
            pairs.append(
                RedundancyPair(
                    feature_a=conflict,
                    feature_b=feature,
                    spearman=max_corr,
                    dropped=feature,
                )
            )
    return kept, pairs


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def select_features(df: pd.DataFrame,
                    mi: MIRanking,
                    rfe: RFEResult,
                    spearman_threshold: float = 0.95,
                    max_rows: int | None = 100_000,
                    random_state: int = 1337) -> SelectionResult:
    """Combine MI + RFE, prune by Spearman, and freeze the final set.

    Args:
        df: Input DataFrame (post-cleaning, post-engineering).
        mi: The mutual-information ranking.
        rfe: The RFE result whose ``best_features`` will seed the set.
        spearman_threshold: Absolute Spearman cutoff. Defaults to ``0.95``.
        max_rows: If set, rows are subsampled to at most this many for the
            Spearman matrix computation.
        random_state: Seed for the subsample.

    Returns:
        A populated :class:`SelectionResult`.

    Raises:
        FeatureError: If no features survive or the matrix cannot be
            computed.
    """
    if not 0.0 < spearman_threshold <= 1.0:
        raise FeatureError(
            f"spearman_threshold must be in (0, 1]; got {spearman_threshold}"
        )
    with Timer("features.selection") as t:
        candidates = list(rfe.best_features) or mi.top_k(40)
        if not candidates:
            raise FeatureError("no candidate features from MI or RFE")
        # Keep only candidates actually present in the frame.
        candidates = [f for f in candidates if f in df.columns]
        if not candidates:
            raise FeatureError("no candidate feature is present in the frame")

        working = df
        if max_rows is not None and len(df) > max_rows:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
            working = df.loc[np.sort(idx)]

        corr = _spearman_matrix(working, candidates)
        mi_scores = {f: float(mi.scores.get(f, 0.0)) for f in candidates}
        kept, dropped_pairs = _drop_redundant(corr, mi_scores, spearman_threshold)

        if not kept:
            raise FeatureError(
                "selection produced an empty feature set after redundancy pruning"
            )

        # Sort the final set by MI score descending for stable downstream order.
        kept.sort(key=lambda f: -mi_scores.get(f, 0.0))

    result = SelectionResult(
        selected=kept,
        dropped_redundant=dropped_pairs,
        mi_top_k=int(len(mi.scores)),
        rfe_k=int(rfe.best_k),
        spearman_threshold=float(spearman_threshold),
        n_rows=int(len(working)),
        elapsed_seconds=float(t.elapsed or 0.0),
    )
    _LOG.info(
        "selection complete",
        extra={
            "n_selected": len(result.selected),
            "n_dropped_redundant": len(result.dropped_redundant),
            "threshold": spearman_threshold,
        },
    )
    return result


def save_selection(result: SelectionResult) -> dict[str, Path]:
    """Persist the selection to ``artifacts/features/selected.json`` + report.

    Args:
        result: The :class:`SelectionResult` to persist.

    Returns:
        Mapping with ``selected`` and ``report`` destination paths.

    Side effects:
        Writes both files atomically.
    """
    SELECTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        {
            "version": 1,
            "selected": list(result.selected),
            "generated_at": result.generated_at,
            "mi_top_k": result.mi_top_k,
            "rfe_k": result.rfe_k,
            "spearman_threshold": result.spearman_threshold,
        },
        SELECTED_PATH,
        indent=2,
    )
    write_json(result.as_payload(), SELECTION_REPORT_PATH, indent=2)
    _LOG.info(
        "selection saved",
        extra={
            "selected": rel(SELECTED_PATH),
            "report": rel(SELECTION_REPORT_PATH),
            "n_features": len(result.selected),
        },
    )
    return {"selected": SELECTED_PATH, "report": SELECTION_REPORT_PATH}


def load_selected_features() -> list[str]:
    """Read the frozen feature set from disk.

    Returns:
        Ordered list of feature names.

    Raises:
        FeatureError: If the file is missing or malformed.
    """
    if not SELECTED_PATH.exists():
        raise FeatureError(f"selected features not found: {rel(SELECTED_PATH)}")
    try:
        payload = read_json(SELECTED_PATH)
    except Exception as exc:  # noqa: BLE001
        raise FeatureError(f"failed reading {rel(SELECTED_PATH)}: {exc}") from exc
    features = payload.get("selected")
    if not isinstance(features, list) or not features:
        raise FeatureError("selected.json has no 'selected' list")
    return [str(f) for f in features]


def verify_spearman(df: pd.DataFrame,
                    features: Iterable[str],
                    threshold: float = 0.95) -> list[RedundancyPair]:
    """Check whether ``features`` still contains any redundant pair.

    Used by tests and by the API's ``/metrics`` endpoint to prove the
    frozen set is still valid against fresh data (drift check).

    Args:
        df: DataFrame to check.
        features: Feature subset to verify.
        threshold: Absolute Spearman cutoff.

    Returns:
        List of redundant pairs (empty if the set is clean).
    """
    present = [f for f in features if f in df.columns]
    if len(present) < 2:
        return []
    corr = _spearman_matrix(df, present)
    pairs: list[RedundancyPair] = []
    for i, a in enumerate(present):
        for b in present[i + 1 :]:
            value = float(corr.loc[a, b])
            if abs(value) >= threshold:
                pairs.append(
                    RedundancyPair(
                        feature_a=a, feature_b=b, spearman=value, dropped=""
                    )
                )
    return pairs


def coverage_check(df: pd.DataFrame, required: Iterable[str]) -> list[str]:
    """Return the list of required features absent from ``df``.

    Args:
        df: DataFrame to inspect.
        required: Features that must be present.

    Returns:
        List of missing feature names (empty if the frame is complete).
    """
    return [f for f in required if f not in df.columns]