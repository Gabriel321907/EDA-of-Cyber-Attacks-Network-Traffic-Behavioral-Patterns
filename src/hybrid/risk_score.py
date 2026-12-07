# FILE: src/hybrid/risk_score.py
"""Composite 0–100 risk scoring for the hybrid engine.

Blends four signals, each normalised to ``[0, 1]``:

* **rule hit** — fraction of distinct rule families that fired, weighted
  by their severity.
* **anomaly score** — from :class:`src.hybrid.anomaly.AnomalyScorer`.
* **model confidence** — the strongest model's posterior probability for
  its predicted class (margin over the runner-up).
* **family severity** — the coarse severity of the predicted family
  (``benign=0`` … ``heartbleed=95``), taken from
  ``config/config.yaml:hybrid.family_severity``.

The four signals are combined with the weights in
``hybrid.risk_weights`` (default: rule 0.30, anomaly 0.20, model 0.30,
severity 0.20) and rescaled to a 0–100 integer. Every per-row call
returns the contributions as a breakdown so the dashboard's *Prediction
Console* can show the "why" of the score.

Synopsis objective served: §4.8 hybrid (risk_score) + §9 composite
0-100 risk score with per-layer contribution breakdown.

Side effects: none.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config.paths import PATHS
from src.utils.io import load_config
from src.utils.logger import get_logger
from src.utils.validate import HybridError

_LOG = get_logger("hybrid.risk_score")


# --------------------------------------------------------------------------- #
# Defaults / config resolution
# --------------------------------------------------------------------------- #
_DEFAULT_WEIGHTS: dict[str, float] = {
    "rule_hit": 0.30,
    "anomaly": 0.20,
    "model_confidence": 0.30,
    "family_severity": 0.20,
}

_DEFAULT_FAMILY_SEVERITY: dict[str, int] = {
    "benign": 0,
    "botnet": 60,
    "brute_force": 50,
    "dos": 65,
    "ddos": 80,
    "web": 55,
    "infiltration": 90,
    "heartbleed": 95,
}


def _resolve_weights(config: Mapping[str, Any] | None = None) -> dict[str, float]:
    """Return the fusion weights, normalised so they sum to 1.

    Args:
        config: Optional preloaded ``config/config.yaml`` mapping.

    Returns:
        Dict with keys ``rule_hit``, ``anomaly``, ``model_confidence``,
        ``family_severity`` summing to 1.0.

    Raises:
        HybridError: If the weights are malformed.
    """
    raw = config if config is not None else load_config()
    block = (raw.get("hybrid", {}) or {}).get("risk_weights", {}) or {}
    merged = {k: float(block.get(k, v)) for k, v in _DEFAULT_WEIGHTS.items()}
    total = sum(merged.values())
    if total <= 0:
        raise HybridError("fusion weights must sum to a positive value")
    return {k: v / total for k, v in merged.items()}


def _resolve_family_severity(config: Mapping[str, Any] | None = None) -> dict[str, int]:
    """Return the family → severity mapping from config.

    Args:
        config: Optional preloaded ``config/config.yaml``.

    Returns:
        Dict of ``family -> severity``.
    """
    raw = config if config is not None else load_config()
    block = (raw.get("hybrid", {}) or {}).get("family_severity", {}) or {}
    merged = dict(_DEFAULT_FAMILY_SEVERITY)
    for family, value in block.items():
        try:
            merged[str(family)] = int(value)
        except (TypeError, ValueError):
            continue
    return merged


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class RiskBreakdown:
    """Per-row contributions to the composite risk score.

    Attributes:
        rule_hit: Normalised rule contribution in ``[0, 1]``.
        anomaly: Normalised anomaly contribution in ``[0, 1]``.
        model_confidence: Normalised model contribution in ``[0, 1]``.
        family_severity: Normalised family-severity contribution in
            ``[0, 1]``.
        weights: The fusion weights used.
        raw: The weighted scalar sum in ``[0, 1]`` (before rescaling to
            0–100).
    """

    rule_hit: float = 0.0
    anomaly: float = 0.0
    model_confidence: float = 0.0
    family_severity: float = 0.0
    weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    raw: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all signals, weights and the raw sum.
        """
        return {
            "rule_hit": float(self.rule_hit),
            "anomaly": float(self.anomaly),
            "model_confidence": float(self.model_confidence),
            "family_severity": float(self.family_severity),
            "weights": {k: float(v) for k, v in self.weights.items()},
            "raw": float(self.raw),
        }


@dataclass
class RiskScore:
    """Composite risk for a single row.

    Attributes:
        score: Integer risk in ``[0, 100]``.
        breakdown: :class:`RiskBreakdown` for the same row.
        family: The predicted family (used in the severity lookup).
    """

    score: int = 0
    breakdown: RiskBreakdown = field(default_factory=RiskBreakdown)
    family: str = "benign"

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with ``score``, ``family`` and ``breakdown``.
        """
        return {
            "score": int(self.score),
            "family": self.family,
            "breakdown": self.breakdown.as_dict(),
        }


@dataclass
class BatchedRiskScores:
    """Per-row risk scores for a whole batch.

    Attributes:
        scores: ``(n_rows,)`` integer array in ``[0, 100]``.
        breakdowns: List of :class:`RiskBreakdown`, one per row.
        families: ``(n_rows,)`` object array of predicted families.
        weights: The fusion weights used (same for every row).
    """

    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype="int64"))
    breakdowns: list[RiskBreakdown] = field(default_factory=list)
    families: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=object))
    weights: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))

    def to_frame(self, index: pd.Index) -> pd.DataFrame:
        """Convert to a tidy DataFrame aligned to ``index``.

        Args:
            index: Index to attach.

        Returns:
            DataFrame with one column per signal plus ``risk_score`` and
            ``risk_family``.
        """
        if not self.breakdowns:
            return pd.DataFrame(
                columns=["rule_hit", "anomaly", "model_confidence",
                         "family_severity", "raw", "risk_score", "risk_family"],
                index=index,
            )
        rows = []
        for i, bd in enumerate(self.breakdowns):
            rows.append(
                {
                    "rule_hit": bd.rule_hit,
                    "anomaly": bd.anomaly,
                    "model_confidence": bd.model_confidence,
                    "family_severity": bd.family_severity,
                    "raw": bd.raw,
                    "risk_score": int(self.scores[i]),
                    "risk_family": str(self.families[i]) if i < len(self.families) else "",
                }
            )
        return pd.DataFrame(rows, index=index)

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-serialisable summary.

        Returns:
            Dict with mean/max score and weight table.
        """
        return {
            "n_rows": int(len(self.scores)),
            "mean": float(self.scores.mean()) if len(self.scores) else 0.0,
            "max": int(self.scores.max()) if len(self.scores) else 0,
            "weights": {k: float(v) for k, v in self.weights.items()},
        }


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #
def normalise_rules(hits: Sequence[Mapping[str, Any]],
                    families: Sequence[str] | None = None) -> np.ndarray:
    """Normalise per-row rule hits into ``[0, 1]``.

    Args:
        hits: Iterable of rule-hit mappings, each with ``family``,
            ``severity`` and ``mask`` (boolean ``pd.Series`` or boolean
            numpy array aligned to the rows being scored).
        families: Optional per-row predicted-family array. When provided
            we down-weight rules whose family does not match the
            prediction; otherwise all rules are counted equally.

    Returns:
        ``(n_rows,)`` ``float32`` array of normalised rule contributions.
    """
    if not hits:
        return np.zeros((0,), dtype="float32")
    first = hits[0]
    mask = first.get("mask") if isinstance(first, Mapping) else None
    n_rows = int(len(mask)) if mask is not None else 0
    if n_rows == 0:
        return np.zeros((0,), dtype="float32")
    # Severity-weighted sum across rules, saturating at 1.
    accum = np.zeros(n_rows, dtype="float64")
    severity_total = 0.0
    for hit in hits:
        severity = float(hit.get("severity", 0.0) or 0.0)
        if severity <= 0.0:
            continue
        rule_mask = hit.get("mask")
        if rule_mask is None:
            continue
        rule_mask_arr = np.asarray(rule_mask, dtype=bool)
        if rule_mask_arr.shape[0] != n_rows:
            continue
        family = str(hit.get("family", ""))
        weight = severity
        if families is not None:
            family_arr = np.asarray(list(families), dtype=object)
            if family_arr.shape[0] == n_rows:
                match = (family_arr == family)
                weight_vec = np.where(match, severity, severity * 0.5)
            else:
                weight_vec = np.full(n_rows, severity)
        else:
            weight_vec = np.full(n_rows, severity)
        accum += rule_mask_arr.astype("float64") * weight_vec
        severity_total += severity
    if severity_total > 0.0:
        accum = np.clip(accum / severity_total, 0.0, 1.0)
    else:
        accum = np.zeros(n_rows, dtype="float64")
    return accum.astype("float32")


def normalise_confidence(probabilities: np.ndarray,
                         top_k: int = 2) -> np.ndarray:
    """Normalise model confidence as the margin between top-1 and top-k.

    Args:
        probabilities: ``(n_rows, n_classes)`` posterior matrix.
        top_k: Runner-up index (2 for top-1 vs top-2).

    Returns:
        ``(n_rows,)`` ``float32`` array in ``[0, 1]``. A confident
        prediction has a large margin; uniform posteriors give ``0``.
    """
    if probabilities.size == 0:
        return np.zeros((0,), dtype="float32")
    k = max(2, min(int(top_k), probabilities.shape[1]))
    sorted_probs = -np.sort(-probabilities, axis=1)
    margin = sorted_probs[:, 0] - sorted_probs[:, k - 1]
    return np.clip(margin, 0.0, 1.0).astype("float32")


def normalise_family(families: Sequence[str],
                     severity_map: Mapping[str, int] | None = None) -> np.ndarray:
    """Map each family to its normalised severity in ``[0, 1]``.

    Args:
        families: Per-row predicted families.
        severity_map: Optional severity map; defaults to
            :data:`_DEFAULT_FAMILY_SEVERITY`.

    Returns:
        ``(n_rows,)`` ``float32`` array.
    """
    mapping = dict(severity_map) if severity_map else dict(_DEFAULT_FAMILY_SEVERITY)
    ceiling = float(max(mapping.values()) or 1.0)
    return np.asarray(
        [float(mapping.get(str(f), 0)) / ceiling for f in families],
        dtype="float32",
    )


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #
def compute_risk_scores(rule_hits: Sequence[Mapping[str, Any]],
                        anomaly_scores: np.ndarray,
                        probabilities: np.ndarray,
                        families: Sequence[str],
                        weights: Mapping[str, float] | None = None,
                        family_severity: Mapping[str, int] | None = None,
                        index: pd.Index | None = None) -> BatchedRiskScores:
    """Compute the composite 0–100 risk score for a batch.

    Args:
        rule_hits: Iterable of rule-hit mappings (each with ``family``,
            ``severity`` and ``mask``).
        anomaly_scores: ``(n_rows,)`` normalised anomaly scores in
            ``[0, 1]``.
        probabilities: ``(n_rows, n_classes)`` model posteriors.
        families: Per-row predicted families.
        weights: Optional override for the fusion weights. Defaults to
            ``config.hybrid.risk_weights``.
        family_severity: Optional override for the family-severity map.
        index: Optional pandas index for the returned frame.

    Returns:
        A populated :class:`BatchedRiskScores`.

    Raises:
        HybridError: If inputs are inconsistent in length.
    """
    n_rows = int(len(families))
    if n_rows == 0:
        return BatchedRiskScores()
    anomaly_arr = np.asarray(anomaly_scores, dtype="float32")
    if anomaly_arr.shape[0] != n_rows:
        raise HybridError(
            f"anomaly_scores length {anomaly_arr.shape[0]} != families length {n_rows}"
        )
    probs_arr = np.asarray(probabilities, dtype="float64")
    if probs_arr.ndim != 2 or probs_arr.shape[0] != n_rows:
        raise HybridError(
            f"probabilities shape {probs_arr.shape} incompatible with {n_rows} rows"
        )

    resolved_weights = dict(weights) if weights else _resolve_weights()
    total = sum(resolved_weights.values())
    if total <= 0:
        raise HybridError("fusion weights must sum to a positive value")
    resolved_weights = {k: float(v) / total for k, v in resolved_weights.items()}

    resolved_severity = dict(family_severity) if family_severity else _resolve_family_severity()

    rule_component = normalise_rules(rule_hits, families=families)
    if rule_component.shape[0] != n_rows:
        rule_component = np.zeros(n_rows, dtype="float32")
    anomaly_component = np.clip(anomaly_arr, 0.0, 1.0)
    confidence_component = normalise_confidence(probs_arr)
    family_component = normalise_family(families, resolved_severity)

    raw = (
        resolved_weights["rule_hit"] * rule_component
        + resolved_weights["anomaly"] * anomaly_component
        + resolved_weights["model_confidence"] * confidence_component
        + resolved_weights["family_severity"] * family_component
    )
    raw = np.clip(raw, 0.0, 1.0)
    scores = np.round(raw * 100.0).astype("int64")

    breakdowns = [
        RiskBreakdown(
            rule_hit=float(rule_component[i]),
            anomaly=float(anomaly_component[i]),
            model_confidence=float(confidence_component[i]),
            family_severity=float(family_component[i]),
            weights=dict(resolved_weights),
            raw=float(raw[i]),
        )
        for i in range(n_rows)
    ]

    _LOG.debug(
        "risk scores computed",
        extra={
            "n_rows": n_rows,
            "mean": float(scores.mean()),
            "max": int(scores.max()),
        },
    )
    return BatchedRiskScores(
        scores=scores,
        breakdowns=breakdowns,
        families=np.asarray(list(families), dtype=object),
        weights=dict(resolved_weights),
    )


def score_one(rule_hits: Sequence[Mapping[str, Any]],
              anomaly_score: float,
              probabilities: np.ndarray,
              family: str) -> RiskScore:
    """Compute a single risk score.

    Args:
        rule_hits: Rule-hit mappings (each with ``family``, ``severity``
            and either ``mask`` (array of length 1) or ``fired`` bool).
        anomaly_score: Normalised anomaly score in ``[0, 1]``.
        probabilities: ``(1, n_classes)`` posterior matrix.
        family: Predicted family.

    Returns:
        A populated :class:`RiskScore`.

    Raises:
        HybridError: If inputs are inconsistent.
    """
    normalised_hits = []
    for hit in rule_hits:
        if "mask" in hit:
            mask = hit["mask"]
            arr = np.asarray(mask if isinstance(mask, np.ndarray) else list(mask), dtype=bool)
            if arr.size == 0:
                continue
            arr = arr.reshape(-1)[:1]
        else:
            arr = np.array([bool(hit.get("fired", False))], dtype=bool)
        normalised_hits.append(
            {
                "family": str(hit.get("family", "")),
                "severity": float(hit.get("severity", 0.0) or 0.0),
                "mask": arr,
            }
        )

    batch = compute_risk_scores(
        rule_hits=normalised_hits,
        anomaly_scores=np.array([float(anomaly_score)], dtype="float32"),
        probabilities=np.asarray(probabilities, dtype="float64").reshape(1, -1),
        families=[str(family)],
    )
    if not batch.breakdowns:
        return RiskScore(score=0, family=str(family))
    return RiskScore(
        score=int(batch.scores[0]),
        breakdown=batch.breakdowns[0],
        family=str(family),
    )