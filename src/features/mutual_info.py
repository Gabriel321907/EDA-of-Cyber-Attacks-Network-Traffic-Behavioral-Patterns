# FILE: src/features/mutual_info.py
"""Mutual-information ranking of features.

Computes mutual information between each numeric feature and the target
(class label, then family) using scikit-learn's
:func:`sklearn.feature_selection.mutual_info_classif`. Results are cached
as a tidy DataFrame and consumed by:

* :mod:`src.features.rfe` to seed the RFE walk,
* :mod:`src.features.selection` to freeze the final feature set,
* the dashboard's *Correlation & Feature Selection* page (MI bar chart).

Synopsis objective served: §4.4 features (mutual info), dashboard §4.13
page 04.

Side effects: none unless :func:`save_mi_ranking` is called.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif

from config.paths import PATHS, rel
from src.features.engineering import feature_columns
from src.utils.io import write_json, write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("features.mutual_info")

MI_PATH: Path = PATHS.artifacts_features / "mutual_info.parquet"
MI_META_PATH: Path = PATHS.artifacts_features / "mutual_info_meta.json"


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class MIRanking:
    """Mutual-information ranking of features.

    Attributes:
        scores: Series indexed by feature name, sorted descending by
            mutual-info score against ``target``.
        target: Name of the label column used for ranking
            (``"label"`` or ``"family"``).
        n_samples: Number of rows the ranking was computed on.
        random_state: Seed used.
        elapsed_seconds: Wall-clock cost.
    """

    scores: pd.Series = field(default_factory=lambda: pd.Series(dtype="float64"))
    target: str = "label"
    n_samples: int = 0
    random_state: int = 1337
    elapsed_seconds: float = 0.0

    def as_frame(self) -> pd.DataFrame:
        """Return the ranking as a tidy DataFrame.

        Returns:
            DataFrame with columns ``feature``, ``mutual_info``, ``rank``.
        """
        if self.scores.empty:
            return pd.DataFrame(columns=["feature", "mutual_info", "rank"])
        df = self.scores.rename("mutual_info").reset_index()
        df = df.rename(columns={"index": "feature"})
        df["rank"] = np.arange(1, len(df) + 1)
        return df[["feature", "mutual_info", "rank"]]

    def top_k(self, k: int) -> list[str]:
        """Return the top-``k`` feature names by MI score.

        Args:
            k: Number of features to keep.

        Returns:
            List of feature names. If ``k`` exceeds the number of features,
            returns all of them.
        """
        if k <= 0 or self.scores.empty:
            return []
        return list(self.scores.head(k).index)


# --------------------------------------------------------------------------- #
# Core computation
# --------------------------------------------------------------------------- #
def compute_mutual_info(df: pd.DataFrame,
                        feature_names: Iterable[str] | None = None,
                        target: str = "label",
                        random_state: int = 1337,
                        n_neighbors: int = 3,
                        max_rows: int | None = 200_000) -> MIRanking:
    """Rank features by mutual information against ``target``.

    Args:
        df: Input DataFrame containing ``target`` and numeric features.
        feature_names: Optional feature subset. Defaults to every numeric
            column excluding ``label`` and ``family``.
        target: Target column name (``"label"`` or ``"family"``).
        random_state: Seed for the underlying estimator.
        n_neighbors: Number of neighbours used by the k-NN MI estimator.
        max_rows: If set, rows are randomly subsampled to at most this many
            rows before fitting (MI is expensive on very large frames).

    Returns:
        A populated :class:`MIRanking`.

    Raises:
        FeatureError: If the target is missing or no numeric features remain.
    """
    if target not in df.columns:
        raise FeatureError(f"target column {target!r} not present in DataFrame")
    features = list(feature_names) if feature_names is not None else feature_columns(df)
    if not features:
        raise FeatureError("no numeric features available for mutual information")

    with Timer("mutual_info") as t:
        working = df
        if max_rows is not None and len(df) > max_rows:
            rng = np.random.default_rng(random_state)
            idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
            working = df.loc[np.sort(idx)]
        X = working[features].astype("float32").fillna(0.0).to_numpy()
        y = working[target].astype("category").cat.codes.to_numpy()
        try:
            mi = mutual_info_classif(
                X, y,
                discrete_features=False,
                n_neighbors=n_neighbors,
                random_state=random_state,
            )
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"mutual_info_classif failed: {exc}") from exc

    scores = pd.Series(mi, index=features, dtype="float64").sort_values(ascending=False)
    result = MIRanking(
        scores=scores,
        target=target,
        n_samples=int(len(working)),
        random_state=int(random_state),
        elapsed_seconds=float(t.elapsed or 0.0),
    )
    _LOG.info(
        "mutual information computed",
        extra={
            "target": target,
            "n_features": len(scores),
            "n_samples": result.n_samples,
            "top_feature": scores.index[0] if len(scores) else None,
        },
    )
    return result


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_mi_ranking(ranking: MIRanking) -> dict[str, Path]:
    """Persist the MI ranking to Parquet + JSON metadata.

    Args:
        ranking: The :class:`MIRanking` to save.

    Returns:
        Mapping with ``parquet`` and ``meta`` destination paths.

    Side effects:
        Writes ``artifacts/features/mutual_info.parquet`` and
        ``artifacts/features/mutual_info_meta.json``.
    """
    MI_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_parquet(ranking.as_frame(), MI_PATH)
    write_json(
        {
            "target": ranking.target,
            "n_samples": ranking.n_samples,
            "random_state": ranking.random_state,
            "n_features": int(len(ranking.scores)),
            "elapsed_seconds": ranking.elapsed_seconds,
            "top_20": ranking.top_k(20),
        },
        MI_META_PATH,
        indent=2,
    )
    _LOG.info(
        "mutual info saved",
        extra={"parquet": rel(MI_PATH), "meta": rel(MI_META_PATH)},
    )
    return {"parquet": MI_PATH, "meta": MI_META_PATH}


def load_mi_ranking() -> MIRanking:
    """Load the persisted MI ranking.

    Returns:
        A populated :class:`MIRanking`.

    Raises:
        FeatureError: If the ranking file is missing or malformed.
    """
    if not MI_PATH.exists():
        raise FeatureError(f"mutual info not found: {rel(MI_PATH)}")
    df = pd.read_parquet(MI_PATH)
    if "feature" not in df.columns or "mutual_info" not in df.columns:
        raise FeatureError("mutual info parquet missing required columns")
    df = df.sort_values("mutual_info", ascending=False).reset_index(drop=True)
    scores = pd.Series(df["mutual_info"].to_numpy(), index=df["feature"].tolist())
    target = "label"
    n_samples = int(len(df))
    random_state = 1337
    if MI_META_PATH.exists():
        import json

        try:
            meta = json.loads(MI_META_PATH.read_text(encoding="utf-8"))
            target = str(meta.get("target", "label"))
            n_samples = int(meta.get("n_samples", n_samples))
            random_state = int(meta.get("random_state", random_state))
        except (OSError, json.JSONDecodeError):
            pass
    return MIRanking(
        scores=scores,
        target=target,
        n_samples=n_samples,
        random_state=random_state,
    )