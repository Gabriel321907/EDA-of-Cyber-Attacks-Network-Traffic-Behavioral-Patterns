# FILE: api/schemas.py
"""Pydantic v2 schemas for the CybersecurityEDA HTTP API.

Every request and response body is defined here so that the FastAPI
routes, the OpenAPI docs, and the tests share a single source of truth.

Versioning note: the schemas are stable across the ``v1`` API. Fields may
be *added* without breaking change; renaming or removing requires a new
major version. ``model_config = ConfigDict(extra="forbid")`` is used on
request payloads to reject typo'd fields loudly instead of silently.

Synopsis objective served: §4.12 API — Pydantic v2 request/response
models.

Side effects: none.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


# --------------------------------------------------------------------------- #
# Shared
# --------------------------------------------------------------------------- #
VerdictLiteral = Literal["BENIGN", "SUSPICIOUS", "MALICIOUS"]
FamilyLiteral = Literal[
    "benign",
    "brute_force",
    "dos",
    "ddos",
    "web",
    "infiltration",
    "botnet",
    "heartbleed",
]


class LayerContribution(BaseModel):
    """Per-layer contribution to the composite risk score.

    Attributes:
        rule_hit: Normalised rule contribution in ``[0, 1]``.
        anomaly: Normalised anomaly contribution in ``[0, 1]``.
        model_confidence: Normalised model contribution in ``[0, 1]``.
        family_severity: Normalised severity contribution in ``[0, 1]``.
        weights: The fusion weights used.
        raw: Weighted scalar sum in ``[0, 1]``.
    """

    model_config = ConfigDict(extra="ignore")

    rule_hit: float = Field(default=0.0, ge=0.0, le=1.0)
    anomaly: float = Field(default=0.0, ge=0.0, le=1.0)
    model_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    family_severity: float = Field(default=0.0, ge=0.0, le=1.0)
    weights: dict[str, float] = Field(default_factory=dict)
    raw: float = Field(default=0.0, ge=0.0, le=1.0)


class Narrative(BaseModel):
    """Human-readable explanation for a verdict.

    Attributes:
        summary: One-sentence verdict summary.
        why: One-to-two-sentence rationale.
        response: Response paragraph (MITRE + mitigations).
        mitigation_actions: Concrete actions.
        mitre_technique_ids: ATT&CK technique ids.
        mitre_tactics: ATT&CK tactics.
        packet_label: Packet tag, e.g. ``ddos-malicious-pkt``.
        full_text: Rendered narrative.
    """

    model_config = ConfigDict(extra="ignore")

    summary: str = ""
    why: str = ""
    response: str = ""
    mitigation_actions: list[str] = Field(default_factory=list)
    mitre_technique_ids: list[str] = Field(default_factory=list)
    mitre_tactics: list[str] = Field(default_factory=list)
    packet_label: str = ""
    full_text: str = ""


# --------------------------------------------------------------------------- #
# Predictions
# --------------------------------------------------------------------------- #
class FlowFeatures(BaseModel):
    """Feature mapping for a single flow prediction.

    The payload is a free-form mapping of canonical feature names to
    numeric values. Unknown keys are allowed (they are dropped before
    scoring) so the client can send the raw row without pre-filtering.

    Attributes:
        features: Mapping of feature name to numeric value.
    """

    model_config = ConfigDict(extra="allow")

    features: dict[str, float] = Field(default_factory=dict)

    @field_validator("features", mode="before")
    @classmethod
    def _coerce_features(cls, value: Any) -> dict[str, float]:
        """Coerce feature values to floats, dropping non-numeric entries.

        Args:
            value: The raw input.

        Returns:
            Dict of feature name to float.

        Raises:
            ValueError: If the input is not a mapping.
        """
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("features must be an object of name->number")
        cleaned: dict[str, float] = {}
        for key, raw in value.items():
            try:
                cleaned[str(key)] = float(raw)
            except (TypeError, ValueError):
                continue
        return cleaned


class PredictRequest(BaseModel):
    """Single-flow prediction request.

    Attributes:
        flow: Feature mapping for the flow.
        explain: If ``True``, include the narrative and feature
            attributions in the response.
    """

    model_config = ConfigDict(extra="forbid")

    flow: FlowFeatures
    explain: bool = True


class BatchPredictRequest(BaseModel):
    """Batch prediction request.

    Attributes:
        rows: List of feature mappings.
        explain: If ``True``, include narratives per row.
    """

    model_config = ConfigDict(extra="forbid")

    rows: list[dict[str, float]] = Field(default_factory=list)
    explain: bool = False

    @field_validator("rows", mode="before")
    @classmethod
    def _coerce_rows(cls, value: Any) -> list[dict[str, float]]:
        """Coerce each row to a dict of floats.

        Args:
            value: The raw input.

        Returns:
            List of dicts of name → float.

        Raises:
            ValueError: If ``value`` is not a list.
        """
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("rows must be a list of objects")
        cleaned: list[dict[str, float]] = []
        for row in value:
            if not isinstance(row, dict):
                raise ValueError("each row must be an object of name->number")
            coerced: dict[str, float] = {}
            for key, raw in row.items():
                try:
                    coerced[str(key)] = float(raw)
                except (TypeError, ValueError):
                    continue
            cleaned.append(coerced)
        return cleaned


class FeatureContribution(BaseModel):
    """Signed attribution for one feature.

    Attributes:
        feature: Canonical feature name.
        value: Raw feature value.
        shap_value: Signed SHAP value.
        weight: Signed LIME weight (used when SHAP is unavailable).
    """

    model_config = ConfigDict(extra="ignore")

    feature: str
    value: float = 0.0
    shap_value: float = 0.0
    weight: float = 0.0


class PredictionResponse(BaseModel):
    """Prediction response for a single flow.

    Attributes:
        packet_label: Short tag ``<family>[-<label>][-<verdict>]-pkt``.
        verdict: Final hybrid verdict.
        risk_score: Composite 0–100 risk.
        breakdown: Per-layer contributions.
        family: Predicted family.
        label: Predicted canonical label.
        confidence: Model posterior for the predicted class.
        contributing_layers: Layers that contributed non-zero signal.
        matched_rule_ids: Rules that fired for this row.
        mitre_technique_ids: ATT&CK technique ids.
        narrative: Human-readable explanation (when ``explain=True``).
        attributions: Top SHAP / LIME feature contributions.
        ngram_attribution: Top FlowLang tokens.
    """

    model_config = ConfigDict(extra="ignore")

    packet_label: str = ""
    verdict: VerdictLiteral = "BENIGN"
    risk_score: int = Field(default=0, ge=0, le=100)
    breakdown: LayerContribution = Field(default_factory=LayerContribution)
    family: FamilyLiteral | str = "benign"
    label: str = "benign"
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    contributing_layers: list[str] = Field(default_factory=list)
    matched_rule_ids: list[str] = Field(default_factory=list)
    mitre_technique_ids: list[str] = Field(default_factory=list)
    narrative: Narrative | None = None
    attributions: list[FeatureContribution] = Field(default_factory=list)
    ngram_attribution: list[tuple[str, float]] = Field(default_factory=list)


class BatchPredictionResponse(BaseModel):
    """Prediction response for a batch.

    Attributes:
        rows: One :class:`PredictionResponse` per input row.
        n_rows: Number of rows processed.
        counts: Per-verdict row counts.
        generated_at: ISO-8601 timestamp.
    """

    model_config = ConfigDict(extra="ignore")

    rows: list[PredictionResponse] = Field(default_factory=list)
    n_rows: int = 0
    counts: dict[str, int] = Field(default_factory=dict)
    generated_at: str = ""


# --------------------------------------------------------------------------- #
# Explanation
# --------------------------------------------------------------------------- #
class ExplainRequest(BaseModel):
    """Standalone explanation request.

    Attributes:
        flow: Feature mapping.
        top_k: Number of attributions to return.
        backend: ``"shap"``, ``"lime"`` or ``"auto"`` (default).
    """

    model_config = ConfigDict(extra="forbid")

    flow: FlowFeatures
    top_k: int = Field(default=15, ge=1, le=100)
    backend: Literal["shap", "lime", "auto"] = "auto"


class ExplainResponse(BaseModel):
    """Standalone explanation response.

    Attributes:
        verdict: The hybrid verdict for the row (for convenience).
        backend: Attribution backend actually used.
        attributions: Top feature attributions.
        ngram_attribution: Top FlowLang tokens.
        narrative: Rendered narrative.
    """

    model_config = ConfigDict(extra="ignore")

    verdict: VerdictLiteral = "BENIGN"
    backend: str = "shap"
    attributions: list[FeatureContribution] = Field(default_factory=list)
    ngram_attribution: list[tuple[str, float]] = Field(default_factory=list)
    narrative: Narrative | None = None


# --------------------------------------------------------------------------- #
# Metrics / health
# --------------------------------------------------------------------------- #
class ModelCardSummary(BaseModel):
    """Lightweight model card view for the ``/metrics`` endpoint.

    Attributes:
        name: Model name.
        version: Semver.
        family: Model family.
        metrics: Aggregate metrics.
        latency: Latency summary in milliseconds.
        trained_at: ISO-8601 timestamp of training.
        intended_use: Short summary of the model's purpose.
    """

    model_config = ConfigDict(extra="ignore")

    name: str
    version: str = ""
    family: str = ""
    metrics: dict[str, float] = Field(default_factory=dict)
    latency: dict[str, float] = Field(default_factory=dict)
    trained_at: str = ""
    intended_use: str = ""


class MetricsResponse(BaseModel):
    """Response for ``/metrics``.

    Attributes:
        generated_at: ISO-8601 timestamp.
        models: One :class:`ModelCardSummary` per model.
        best_per_metric: Mapping ``metric -> model name``.
    """

    model_config = ConfigDict(extra="ignore")

    generated_at: str = ""
    models: list[ModelCardSummary] = Field(default_factory=list)
    best_per_metric: dict[str, str] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response for ``/health``.

    Attributes:
        status: ``"ok"`` when every required model is loaded.
        version: API version string.
        warm: Whether the models are warm.
        loaded_models: Mapping ``model_name -> active_version``.
        feature_version: Active feature-set version.
        uptime_seconds: Seconds since process start.
    """

    model_config = ConfigDict(extra="ignore")

    status: Literal["ok", "degraded"] = "ok"
    version: str = "0.1.0"
    warm: bool = False
    loaded_models: dict[str, str] = Field(default_factory=dict)
    feature_version: str = ""
    uptime_seconds: float = 0.0


# --------------------------------------------------------------------------- #
# Errors
# --------------------------------------------------------------------------- #
class ErrorResponse(BaseModel):
    """Standard error envelope.

    Attributes:
        error: Short machine-readable error code.
        message: Human-readable message.
        request_id: Request id assigned by middleware.
        details: Optional structured details.
    """

    model_config = ConfigDict(extra="ignore")

    error: str
    message: str = ""
    request_id: str = ""
    details: dict[str, Any] = Field(default_factory=dict)