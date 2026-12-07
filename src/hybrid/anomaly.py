# FILE: src/hybrid/anomaly.py
"""Anomaly layer for the hybrid engine.

Wraps the benign autoencoder (``src.deep.autoencoder.Autoencoder``) behind a
stable interface so the fusion layer does not need to know whether the
underlying anomaly score is:

* reconstruction error from the autoencoder,
* Isolation-Forest score from the cleaning stage,
* any future unsupervised detector.

Every backend returns a **normalised anomaly score** in ``[0, 1]`` where
``0.0`` = definitely normal and ``1.0`` = definitely anomalous, plus a
boolean ``is_anomaly`` flag using the fitted threshold. Both are surfaced
per row, so the fusion layer can blend them with rule hits and model
confidence without re-thresholding.

Two concrete backends are provided:

* :class:`AutoencoderScorer` — wraps a fitted
  :class:`~src.deep.autoencoder.Autoencoder`.
* :class:`IsolationForestScorer` — wraps a fitted
  :class:`~src.cleaning.outliers.IsolationForest`-compatible estimator
  (any object exposing ``decision_function``).

The base :class:`AnomalyScorer` is an abstract protocol so callers can plug
custom detectors via :class:`NullScorer` (a no-op that always returns
``0.0``) or any duck-typed object.

Synopsis objective served: §4.8 hybrid (anomaly layer).

Side effects: none (all scoring is in-memory).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.validate import HybridError

_LOG = get_logger("hybrid.anomaly")


# --------------------------------------------------------------------------- #
# Protocol
# --------------------------------------------------------------------------- #
class AnomalyScorer(Protocol):
    """Protocol implemented by every anomaly backend."""

    name: str

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return a normalised anomaly score in ``[0, 1]`` per row.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``float32`` array.
        """
        ...

    def flag(self, X: np.ndarray) -> np.ndarray:
        """Return a boolean anomaly flag per row.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``uint8`` array (1 = anomaly).
        """
        ...


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class AnomalyResult:
    """Per-row anomaly output from any backend.

    Attributes:
        scores: Normalised anomaly scores in ``[0, 1]``.
        flags: Boolean anomaly flags (``uint8``).
        threshold: The threshold used to derive ``flags`` (may be ``None``
            for backends that threshold internally).
        scorer_name: Identifier of the backend that produced the result.
        rows_processed: Number of rows scored.
    """

    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype="float32"))
    flags: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype="uint8"))
    threshold: float | None = None
    scorer_name: str = ""
    rows_processed: int = 0

    def as_series(self, index: pd.Index) -> pd.DataFrame:
        """Convert the result to a tidy DataFrame aligned to ``index``.

        Args:
            index: Index to attach to the output frame.

        Returns:
            DataFrame with ``anomaly_score`` and ``anomaly_flag`` columns.
        """
        return pd.DataFrame(
            {
                "anomaly_score": self.scores,
                "anomaly_flag": self.flags.astype("uint8"),
            },
            index=index,
        )

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-serialisable summary.

        Returns:
            Dict with counts and threshold.
        """
        return {
            "scorer": self.scorer_name,
            "n_rows": int(self.rows_processed),
            "n_flagged": int(self.flags.sum()),
            "flag_rate": float(self.flags.mean()) if len(self.flags) else 0.0,
            "score_mean": float(self.scores.mean()) if len(self.scores) else 0.0,
            "score_max": float(self.scores.max()) if len(self.scores) else 0.0,
            "threshold": (None if self.threshold is None else float(self.threshold)),
        }


# --------------------------------------------------------------------------- #
# Autoencoder scorer
# --------------------------------------------------------------------------- #
class AutoencoderScorer:
    """Anomaly scorer wrapping the benign autoencoder.

    Attributes:
        name: ``"autoencoder"``.
        model: The fitted :class:`~src.deep.autoencoder.Autoencoder`.
        threshold: Fitted reconstruction-error threshold.
    """

    name: str = "autoencoder"

    def __init__(self, model: Any) -> None:
        if model is None:
            raise HybridError("AutoencoderScorer requires a fitted autoencoder")
        if getattr(model, "error_distribution", None) is None:
            raise HybridError(
                "autoencoder does not have a fitted error distribution; "
                "call fit_threshold() first"
            )
        self.model = model
        self.threshold: float = float(model.error_distribution.threshold)

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return the normalised reconstruction error.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``float32`` array in ``[0, 1]``.
        """
        try:
            return np.asarray(self.model.normalised_score(X), dtype="float32")
        except Exception as exc:  # noqa: BLE001
            raise HybridError(f"autoencoder scoring failed: {exc}") from exc

    def flag(self, X: np.ndarray) -> np.ndarray:
        """Return the boolean anomaly flag using the fitted threshold.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``uint8`` array.
        """
        try:
            return np.asarray(self.model.flag(X), dtype="uint8")
        except Exception as exc:  # noqa: BLE001
            raise HybridError(f"autoencoder flagging failed: {exc}") from exc


# --------------------------------------------------------------------------- #
# Isolation-Forest scorer
# --------------------------------------------------------------------------- #
class IsolationForestScorer:
    """Anomaly scorer wrapping a fitted Isolation Forest.

    The estimator must expose ``decision_function(X) -> (n_rows,)`` where
    larger values = more normal (the sklearn convention). The scorer
    maps those to ``[0, 1]`` by min-max normalisation over the *training*
    reference scores captured at construction time.

    Attributes:
        name: ``"isolation_forest"``.
        model: The fitted estimator.
        threshold: Decision-function threshold (from a reference
            percentile).
    """

    name: str = "isolation_forest"

    def __init__(self, model: Any, reference_scores: Sequence[float],
                 contamination: float = 0.02) -> None:
        if model is None:
            raise HybridError("IsolationForestScorer requires a fitted estimator")
        if not hasattr(model, "decision_function"):
            raise HybridError("estimator does not implement decision_function")
        scores = np.asarray(list(reference_scores), dtype="float64")
        if scores.size == 0:
            raise HybridError("reference_scores must be non-empty")
        self.model = model
        self.low: float = float(np.quantile(scores, max(0.0, contamination)))
        self.high: float = float(np.quantile(scores, 1.0 - contamination))
        if self.high <= self.low:
            self.high = self.low + 1e-9
        self.threshold = self.low

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return the normalised anomaly score.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``float32`` array in ``[0, 1]``.

        Raises:
            HybridError: If scoring fails.
        """
        try:
            raw = self.model.decision_function(np.asarray(X, dtype="float32"))
        except Exception as exc:  # noqa: BLE001
            raise HybridError(f"isolation-forest scoring failed: {exc}") from exc
        # sklearn decision_function: higher = more normal; invert.
        inverted = -np.asarray(raw, dtype="float64")
        span = (self.high - self.low) if self.high > self.low else 1.0
        normalised = (inverted - (-self.high)) / span
        return np.clip(normalised, 0.0, 1.0).astype("float32")

    def flag(self, X: np.ndarray) -> np.ndarray:
        """Return the boolean anomaly flag.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` ``uint8`` array.
        """
        try:
            raw = self.model.decision_function(np.asarray(X, dtype="float32"))
        except Exception as exc:  # noqa: BLE001
            raise HybridError(f"isolation-forest flagging failed: {exc}") from exc
        return (np.asarray(raw, dtype="float64") <= self.threshold).astype("uint8")


# --------------------------------------------------------------------------- #
# Null scorer
# --------------------------------------------------------------------------- #
class NullScorer:
    """No-op anomaly backend used when no detector is available.

    Always returns zeros; useful for smoke tests and for the serving path
    when the autoencoder has not been trained yet.

    Attributes:
        name: ``"null"``.
    """

    name: str = "null"

    def __init__(self) -> None:
        self.threshold: float | None = None

    def score(self, X: np.ndarray) -> np.ndarray:
        """Return zeros.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` zero array.
        """
        return np.zeros(len(X), dtype="float32")

    def flag(self, X: np.ndarray) -> np.ndarray:
        """Return zeros.

        Args:
            X: Feature matrix.

        Returns:
            ``(n_rows,)`` zero array.
        """
        return np.zeros(len(X), dtype="uint8")


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def score_anomalies(scorer: AnomalyScorer,
                    df: pd.DataFrame,
                    feature_columns: Sequence[str]) -> AnomalyResult:
    """Score every row of ``df`` with ``scorer``.

    Args:
        scorer: Any object implementing the :class:`AnomalyScorer`
            protocol.
        df: Input DataFrame.
        feature_columns: Feature columns matching the scorer's training
            order.

    Returns:
        A populated :class:`AnomalyResult`.

    Raises:
        HybridError: If features are missing or scoring fails.
    """
    if df.empty:
        return AnomalyResult(scorer_name=getattr(scorer, "name", "unknown"))
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise HybridError("no feature column present in DataFrame")
    X = df[present].astype("float32").fillna(0.0).to_numpy()
    try:
        scores = np.asarray(scorer.score(X), dtype="float32")
        flags = np.asarray(scorer.flag(X), dtype="uint8")
    except Exception as exc:  # noqa: BLE001
        raise HybridError(f"anomaly scoring failed: {exc}") from exc
    if scores.shape[0] != flags.shape[0] or scores.shape[0] != df.shape[0]:
        raise HybridError(
            f"anomaly scorer returned wrong shape: scores={scores.shape}, flags={flags.shape}, rows={df.shape[0]}"
        )
    return AnomalyResult(
        scores=scores,
        flags=flags,
        threshold=getattr(scorer, "threshold", None),
        scorer_name=getattr(scorer, "name", "unknown"),
        rows_processed=int(df.shape[0]),
    )


# --------------------------------------------------------------------------- #
# Construction helpers
# --------------------------------------------------------------------------- #
def build_scorer(kind: str,
                 model: Any | None = None,
                 reference_scores: Sequence[float] | None = None) -> AnomalyScorer:
    """Build an :class:`AnomalyScorer` from a discriminator string.

    Args:
        kind: ``"autoencoder"``, ``"isolation_forest"`` or ``"null"``.
        model: Fitted backend model.
        reference_scores: Training-time decision-function scores (required
            for the Isolation-Forest backend).

    Returns:
        A configured :class:`AnomalyScorer`.

    Raises:
        HybridError: If ``kind`` is unknown or inputs are missing.
    """
    if kind == "autoencoder":
        if model is None:
            raise HybridError("autoencoder scorer requires a fitted model")
        return AutoencoderScorer(model=model)
    if kind == "isolation_forest":
        if model is None or reference_scores is None:
            raise HybridError(
                "isolation-forest scorer requires model and reference_scores"
            )
        return IsolationForestScorer(model=model, reference_scores=reference_scores)
    if kind == "null":
        return NullScorer()
    raise HybridError(f"unknown anomaly scorer kind: {kind!r}")