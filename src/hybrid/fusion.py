# FILE: src/hybrid/fusion.py
"""Final decision layer of the hybrid engine.

Fuses the four signals produced upstream:

* rule hits (:mod:`src.hybrid.rules`),
* anomaly score (:mod:`src.hybrid.anomaly`),
* model posteriors (NLP, ANN or deep — caller chooses which to feed),
* the composite risk score (:mod:`src.hybrid.risk_score`).

and produces a single ``Verdict`` per row: **BENIGN**, **SUSPICIOUS** or
**MALICIOUS**, plus a per-layer contribution breakdown and a
``packet_label`` string (``"ddos-malicious-pkt"``, ``"benign-pkt"``, …)
that the dashboard renders on the Prediction Console / Live Monitor
(per ADR-006 and user requirement "rename packets by predicted class").

Two entry points:

* :func:`fuse_batch` — batch path used by the pipeline, the dashboard's
  batch console, and the ``/predict`` endpoint when a CSV is uploaded.
* :func:`fuse_one` — single-row path used by the live monitor and the
  API's ``/predict`` single-flow endpoint.

Thresholds come from ``config/config.yaml:hybrid.verdict_thresholds``:
``benign_max`` = 30, ``suspicious_max`` = 70; anything above 70 is
MALICIOUS. They can be overridden per call.

Synopsis objective served: §4.8 hybrid (fusion); dashboard pages 08 and 09.

Side effects: none.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from config.paths import PATHS
from src.hybrid.risk_score import (
    BatchedRiskScores,
    RiskBreakdown,
    RiskScore,
    compute_risk_scores,
    score_one,
)
from src.ingest.display import packet_label
from src.utils.io import load_config
from src.utils.logger import get_logger
from src.utils.validate import HybridError

_LOG = get_logger("hybrid.fusion")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
_DEFAULT_THRESHOLDS: dict[str, float] = {
    "benign_max": 30.0,
    "suspicious_max": 70.0,
}

_VERDICTS: tuple[str, str, str] = ("BENIGN", "SUSPICIOUS", "MALICIOUS")


def _resolve_thresholds(thresholds: Mapping[str, float] | None = None) -> dict[str, float]:
    """Return the effective verdict thresholds.

    Args:
        thresholds: Optional override with keys ``benign_max`` and
            ``suspicious_max``.

    Returns:
        Dict with both thresholds (floats in ``[0, 100]``).

    Raises:
        HybridError: If ``benign_max >= suspicious_max`` or either is out
            of ``[0, 100]``.
    """
    if thresholds is not None:
        merged = {**_DEFAULT_THRESHOLDS, **{k: float(v) for k, v in thresholds.items()}}
    else:
        raw = load_config()
        block = (raw.get("hybrid", {}) or {}).get("verdict_thresholds", {}) or {}
        merged = {**_DEFAULT_THRESHOLDS, **{k: float(v) for k, v in block.items()}}
    if not (0.0 <= merged["benign_max"] < merged["suspicious_max"] <= 100.0):
        raise HybridError(
            f"invalid verdict thresholds: benign_max={merged['benign_max']}, "
            f"suspicious_max={merged['suspicious_max']}"
        )
    return merged


# --------------------------------------------------------------------------- #
# Verdict dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    """Final decision for a single row.

    Attributes:
        verdict: One of ``BENIGN``, ``SUSPICIOUS``, ``MALICIOUS``.
        risk_score: Composite 0–100 score.
        breakdown: :class:`RiskBreakdown` describing per-layer
            contributions.
        family: Predicted family id.
        label: Predicted canonical label (may equal ``family`` when only
            the family is known).
        confidence: Model posterior for the predicted class.
        packet_label: Short tag ``<family>[-<label>][-<verdict>]-pkt``
            (see :func:`src.ingest.display.packet_label`).
        contributing_layers: Sorted list of layer names that contributed
            non-zero signal (``"rules"``, ``"anomaly"``,
            ``"model"``, ``"severity"``).
        matched_rule_ids: IDs of rules that fired for this row.
        mitre_techniques: Optional list of MITRE ATT&CK technique ids
            (filled by :mod:`src.explain.mitre` downstream).
        generated_at: ISO-8601 timestamp.
    """

    verdict: str = "BENIGN"
    risk_score: int = 0
    breakdown: RiskBreakdown = field(default_factory=RiskBreakdown)
    family: str = "benign"
    label: str = "benign"
    confidence: float = 0.0
    packet_label: str = "benign-pkt"
    contributing_layers: list[str] = field(default_factory=list)
    matched_rule_ids: list[str] = field(default_factory=list)
    mitre_techniques: list[str] = field(default_factory=list)
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields with nested structures expanded.
        """
        return {
            "verdict": self.verdict,
            "risk_score": int(self.risk_score),
            "breakdown": self.breakdown.as_dict(),
            "family": self.family,
            "label": self.label,
            "confidence": float(self.confidence),
            "packet_label": self.packet_label,
            "contributing_layers": list(self.contributing_layers),
            "matched_rule_ids": list(self.matched_rule_ids),
            "mitre_techniques": list(self.mitre_techniques),
            "generated_at": self.generated_at,
        }


@dataclass
class BatchedVerdicts:
    """A batch of :class:`Verdict` objects with vectorised helpers.

    Attributes:
        verdicts: List of :class:`Verdict`, one per row.
        scores: ``(n_rows,)`` integer array of risk scores.
        verdict_codes: ``(n_rows,)`` object array of verdict strings.
        packet_labels: ``(n_rows,)`` object array of packet labels.
        thresholds: The thresholds used.
        weights: The fusion weights used.
    """

    verdicts: list[Verdict] = field(default_factory=list)
    scores: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype="int64"))
    verdict_codes: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=object))
    packet_labels: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=object))
    thresholds: dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_THRESHOLDS))
    weights: dict[str, float] = field(default_factory=dict)

    def to_frame(self, index: pd.Index) -> pd.DataFrame:
        """Return a tidy DataFrame aligned to ``index``.

        Args:
            index: Index to attach to the output.

        Returns:
            DataFrame with columns ``verdict``, ``risk_score``,
            ``packet_label``, ``family``, ``label``, ``confidence``,
            ``contributing_layers``, ``matched_rule_ids``.
        """
        rows: list[dict[str, Any]] = []
        for v in self.verdicts:
            rows.append(
                {
                    "verdict": v.verdict,
                    "risk_score": int(v.risk_score),
                    "packet_label": v.packet_label,
                    "family": v.family,
                    "label": v.label,
                    "confidence": float(v.confidence),
                    "contributing_layers": list(v.contributing_layers),
                    "matched_rule_ids": list(v.matched_rule_ids),
                }
            )
        if not rows:
            return pd.DataFrame(
                columns=["verdict", "risk_score", "packet_label", "family",
                         "label", "confidence", "contributing_layers",
                         "matched_rule_ids"],
                index=index,
            )
        return pd.DataFrame(rows, index=index)

    def counts(self) -> dict[str, int]:
        """Return counts per verdict.

        Returns:
            Dict mapping each verdict string to its row count.
        """
        result = {v: 0 for v in _VERDICTS}
        for v in self.verdicts:
            result[v.verdict] = result.get(v.verdict, 0) + 1
        return result

    def summary(self) -> dict[str, Any]:
        """Return a compact JSON-serialisable summary.

        Returns:
            Dict with total row count, per-verdict counts, thresholds and
            fusion weights.
        """
        return {
            "n_rows": len(self.verdicts),
            "counts": self.counts(),
            "thresholds": {k: float(v) for k, v in self.thresholds.items()},
            "weights": {k: float(v) for k, v in self.weights.items()},
        }


# --------------------------------------------------------------------------- #
# Verdict resolution
# --------------------------------------------------------------------------- #
def verdict_from_score(score: int, thresholds: Mapping[str, float]) -> str:
    """Return the verdict label for ``score``.

    Args:
        score: Integer risk in ``[0, 100]``.
        thresholds: Dict with ``benign_max`` and ``suspicious_max``.

    Returns:
        One of ``BENIGN``, ``SUSPICIOUS``, ``MALICIOUS``.
    """
    if score <= thresholds["benign_max"]:
        return "BENIGN"
    if score <= thresholds["suspicious_max"]:
        return "SUSPICIOUS"
    return "MALICIOUS"


def _contributing_layers(breakdown: RiskBreakdown,
                         epsilon: float = 0.01) -> list[str]:
    """Return the ordered list of layers whose contribution exceeds ε.

    Args:
        breakdown: :class:`RiskBreakdown` for a row.
        epsilon: Minimum contribution to count.

    Returns:
        Layer names in the fixed order ``rules, anomaly, model,
        severity`` (only those above ``epsilon``).
    """
    layers: list[str] = []
    if breakdown.rule_hit > epsilon:
        layers.append("rules")
    if breakdown.anomaly > epsilon:
        layers.append("anomaly")
    if breakdown.model_confidence > epsilon:
        layers.append("model")
    if breakdown.family_severity > epsilon:
        layers.append("severity")
    return layers


# --------------------------------------------------------------------------- #
# Batch entry point
# --------------------------------------------------------------------------- #
def fuse_batch(df: pd.DataFrame,
               rule_hits: Sequence[Mapping[str, Any]],
               anomaly_scores: np.ndarray,
               probabilities: np.ndarray,
               predicted_labels: Sequence[str],
               predicted_families: Sequence[str],
               thresholds: Mapping[str, float] | None = None,
               weights: Mapping[str, float] | None = None) -> BatchedVerdicts:
    """Fuse every signal into a batch of verdicts.

    Args:
        df: Input DataFrame (used only for index and ``len``).
        rule_hits: Rule hits produced by
            :meth:`src.hybrid.rules.RuleSet.evaluate`.
        anomaly_scores: ``(n_rows,)`` normalised anomaly scores in
            ``[0, 1]``.
        probabilities: ``(n_rows, n_classes)`` model posteriors.
        predicted_labels: Per-row predicted canonical labels.
        predicted_families: Per-row predicted families.
        thresholds: Optional override for the verdict thresholds.
        weights: Optional override for the fusion weights.

    Returns:
        A populated :class:`BatchedVerdicts`.

    Raises:
        HybridError: If the input shapes are inconsistent.
    """
    n_rows = int(len(df))
    if n_rows == 0:
        return BatchedVerdicts()
    if len(predicted_labels) != n_rows or len(predicted_families) != n_rows:
        raise HybridError(
            f"label/family length mismatch: labels={len(predicted_labels)}, "
            f"families={len(predicted_families)}, rows={n_rows}"
        )

    resolved_thresholds = _resolve_thresholds(thresholds)
    risk_batch: BatchedRiskScores = compute_risk_scores(
        rule_hits=rule_hits,
        anomaly_scores=anomaly_scores,
        probabilities=probabilities,
        families=predicted_families,
        weights=weights,
        index=df.index,
    )

    # Rule ids that fired for each row (for the narrative + dashboard).
    per_row_rule_ids: list[list[str]] = [[] for _ in range(n_rows)]
    for hit in rule_hits:
        mask = np.asarray(hit.get("mask", np.zeros(n_rows, dtype=bool)), dtype=bool)
        rule_id = str(hit.get("rule_id") or hit.get("id") or "")
        if not rule_id:
            continue
        for i in np.flatnonzero(mask):
            if int(i) < n_rows:
                per_row_rule_ids[int(i)].append(rule_id)

    # Top-class probability for each row.
    probs_arr = np.asarray(probabilities, dtype="float64")
    if probs_arr.ndim != 2 or probs_arr.shape[0] != n_rows:
        raise HybridError(
            f"probabilities shape {probs_arr.shape} incompatible with {n_rows} rows"
        )
    confidence = probs_arr.max(axis=1)

    verdicts: list[Verdict] = []
    for i in range(n_rows):
        score = int(risk_batch.scores[i])
        verdict = verdict_from_score(score, resolved_thresholds)
        breakdown = risk_batch.breakdowns[i]
        family = str(predicted_families[i])
        label = str(predicted_labels[i])
        try:
            packet = packet_label(family=family, label=label, verdict=verdict)
        except ValueError:
            packet = f"{family}-pkt"
        verdicts.append(
            Verdict(
                verdict=verdict,
                risk_score=score,
                breakdown=breakdown,
                family=family,
                label=label,
                confidence=float(confidence[i]),
                packet_label=packet,
                contributing_layers=_contributing_layers(breakdown),
                matched_rule_ids=sorted(set(per_row_rule_ids[i])),
            )
        )

    _LOG.info(
        "fusion complete",
        extra={
            "n_rows": n_rows,
            "counts": {v: sum(1 for vv in verdicts if vv.verdict == v) for v in _VERDICTS},
            "thresholds": resolved_thresholds,
        },
    )
    return BatchedVerdicts(
        verdicts=verdicts,
        scores=risk_batch.scores,
        verdict_codes=np.asarray([v.verdict for v in verdicts], dtype=object),
        packet_labels=np.asarray([v.packet_label for v in verdicts], dtype=object),
        thresholds=resolved_thresholds,
        weights=dict(risk_batch.weights),
    )


# --------------------------------------------------------------------------- #
# Single-row entry point
# --------------------------------------------------------------------------- #
def fuse_one(row: Mapping[str, Any],
             rule_hits: Sequence[Mapping[str, Any]],
             anomaly_score: float,
             probabilities: np.ndarray,
             predicted_label: str,
             predicted_family: str,
             thresholds: Mapping[str, float] | None = None,
             weights: Mapping[str, float] | None = None) -> Verdict:
    """Fuse every signal into a single verdict.

    Args:
        row: The row mapping (used for logging only; not parsed here).
        rule_hits: Rule-hit mappings, each with either a length-1 ``mask``
            or a ``fired`` boolean.
        anomaly_score: Normalised anomaly score in ``[0, 1]``.
        probabilities: ``(1, n_classes)`` posterior matrix.
        predicted_label: Predicted canonical label.
        predicted_family: Predicted family.
        thresholds: Optional override for the verdict thresholds.
        weights: Optional override for the fusion weights.

    Returns:
        A populated :class:`Verdict`.

    Raises:
        HybridError: If the inputs are malformed.
    """
    resolved_thresholds = _resolve_thresholds(thresholds)
    single_risk: RiskScore = score_one(
        rule_hits=rule_hits,
        anomaly_score=float(anomaly_score),
        probabilities=np.asarray(probabilities, dtype="float64").reshape(1, -1),
        family=str(predicted_family),
    )
    verdict = verdict_from_score(int(single_risk.score), resolved_thresholds)
    matched_rule_ids: list[str] = []
    for hit in rule_hits:
        rule_id = str(hit.get("rule_id") or hit.get("id") or "")
        fired = bool(hit.get("fired", False))
        if "mask" in hit:
            mask = hit["mask"]
            try:
                fired = bool(np.asarray(mask).reshape(-1)[0])
            except (IndexError, ValueError):
                fired = False
        if fired and rule_id:
            matched_rule_ids.append(rule_id)

    try:
        packet = packet_label(
            family=str(predicted_family),
            label=str(predicted_label),
            verdict=verdict,
        )
    except ValueError:
        packet = f"{predicted_family}-pkt"

    probs_arr = np.asarray(probabilities, dtype="float64").reshape(-1)
    confidence = float(probs_arr.max()) if probs_arr.size else 0.0

    return Verdict(
        verdict=verdict,
        risk_score=int(single_risk.score),
        breakdown=single_risk.breakdown,
        family=str(predicted_family),
        label=str(predicted_label),
        confidence=confidence,
        packet_label=packet,
        contributing_layers=_contributing_layers(single_risk.breakdown),
        matched_rule_ids=sorted(set(matched_rule_ids)),
    )


# --------------------------------------------------------------------------- #
# Introspection helpers used by the dashboard
# --------------------------------------------------------------------------- #
def verdict_distribution(batch: BatchedVerdicts) -> pd.DataFrame:
    """Return a tidy per-verdict count table suitable for a bar chart.

    Args:
        batch: A :class:`BatchedVerdicts`.

    Returns:
        DataFrame with columns ``verdict`` and ``count``.
    """
    counts = batch.counts()
    return pd.DataFrame(
        [{"verdict": v, "count": counts.get(v, 0)} for v in _VERDICTS]
    )


def breakdown_frame(batch: BatchedVerdicts,
                    index: pd.Index | None = None) -> pd.DataFrame:
    """Return a per-row breakdown frame for the dashboard waterfall.

    Args:
        batch: A :class:`BatchedVerdicts`.
        index: Optional index to attach.

    Returns:
        DataFrame with one row per verdict containing the four
        contributions and the total risk score.
    """
    rows = [
        {
            "risk_score": int(v.risk_score),
            "rule_hit": float(v.breakdown.rule_hit),
            "anomaly": float(v.breakdown.anomaly),
            "model_confidence": float(v.breakdown.model_confidence),
            "family_severity": float(v.breakdown.family_severity),
            "verdict": v.verdict,
            "packet_label": v.packet_label,
        }
        for v in batch.verdicts
    ]
    return pd.DataFrame(rows, index=index if index is not None else None)