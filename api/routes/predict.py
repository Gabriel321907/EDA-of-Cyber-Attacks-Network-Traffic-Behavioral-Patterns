# FILE: api/routes/predict.py
"""Prediction routes: ``POST /predict`` (single) and ``POST /predict/batch``.

Both endpoints run the full hybrid pipeline:

1. Coerce the incoming feature mapping(s) into the active feature order.
2. Score with the NLP model (available) and the ANN model (available).
3. Compute anomaly scores via the state's :class:`AnomalyScorer`.
4. Evaluate the default rule set.
5. Fuse everything through :func:`src.hybrid.fusion.fuse_batch`.
6. Optionally attach SHAP / n-gram attributions and a narrative.

Every response carries:

* the packet label (``<family>[-<label>][-<verdict>]-pkt``),
* the per-layer breakdown of the composite risk score,
* MITRE technique ids,
* a short human-readable narrative.

Errors are returned with the standard error envelope from
:mod:`api.schemas`.

Synopsis objective served: §4.12 API — ``/predict`` (single + batch);
user requirement: "prediction console with feature attribution".

Side effects: none beyond request-scoped computation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Request, status

from api.deps import AppState, get_state, now_iso, require_features, require_warm
from api.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    FeatureContribution,
    LayerContribution,
    Narrative,
    PredictionResponse,
    PredictRequest,
)
from config.paths import PATHS
from src.hybrid.fusion import fuse_batch
from src.hybrid.risk_score import RiskBreakdown
from src.utils.logger import get_logger
from src.utils.validate import HybridError, ModelError

_LOG = get_logger("api.routes.predict")

router = APIRouter(prefix="/predict", tags=["predict"])


# --------------------------------------------------------------------------- #
# Single
# --------------------------------------------------------------------------- #
@router.post(
    "",
    response_model=PredictionResponse,
    summary="Classify a single flow",
    responses={
        200: {"description": "Verdict, risk score and narrative"},
        503: {"description": "Models are not yet warm"},
    },
)
def predict_single(request: PredictRequest,
                   http_request: Request,
                   state: AppState = Depends(require_warm),
                   features: list[str] = Depends(require_features)) -> PredictionResponse:
    """Classify a single flow.

    Args:
        request: The request body.
        http_request: FastAPI request (for logging).
        state: Warmed application state.
        features: Active feature list.

    Returns:
        A populated :class:`PredictionResponse`.

    Raises:
        HTTPException: 400 for malformed payloads; 503 for missing
            models; 500 for unexpected failures.
    """
    try:
        frame = _frame_from_rows([request.flow.features], features)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST,
                            detail={"error": "bad_request", "message": str(exc)}) from exc

    try:
        response = _score_frame(state, frame, explain=request.explain)[0]
    except (ModelError, HybridError) as exc:
        _LOG.error("prediction failed", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "prediction_failed", "message": str(exc)},
        ) from exc
    return response


# --------------------------------------------------------------------------- #
# Batch
# --------------------------------------------------------------------------- #
@router.post(
    "/batch",
    response_model=BatchPredictionResponse,
    summary="Classify a batch of flows",
)
def predict_batch(request: BatchPredictRequest,
                  http_request: Request,
                  state: AppState = Depends(require_warm),
                  features: list[str] = Depends(require_features)) -> BatchPredictionResponse:
    """Classify a batch of flows.

    Args:
        request: Batch request payload.
        http_request: FastAPI request (for logging).
        state: Warmed application state.
        features: Active feature list.

    Returns:
        A populated :class:`BatchPredictionResponse`.

    Raises:
        HTTPException: 400 for malformed payloads; 503 for missing
            models; 500 for unexpected failures.
    """
    if not request.rows:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "bad_request", "message": "rows must be non-empty"},
        )
    try:
        frame = _frame_from_rows(request.rows, features)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "bad_request", "message": str(exc)},
        ) from exc

    try:
        responses = _score_frame(state, frame, explain=request.explain)
    except (ModelError, HybridError) as exc:
        _LOG.error("batch prediction failed", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "prediction_failed", "message": str(exc)},
        ) from exc

    counts: dict[str, int] = {}
    for response in responses:
        counts[response.verdict] = counts.get(response.verdict, 0) + 1
    return BatchPredictionResponse(
        rows=responses,
        n_rows=len(responses),
        counts=counts,
        generated_at=now_iso(),
    )


# --------------------------------------------------------------------------- #
# Core scoring
# --------------------------------------------------------------------------- #
def _frame_from_rows(rows: list[dict[str, float]],
                     features: list[str]) -> pd.DataFrame:
    """Materialise a DataFrame in the active feature order.

    Missing features are filled with ``0.0`` so the models always get a
    full row. Extraneous features are silently dropped (the client may
    send the raw row).

    Args:
        rows: List of feature mappings.
        features: Active feature names.

    Returns:
        A DataFrame aligned to ``features``.

    Raises:
        ValueError: If ``rows`` is empty.
    """
    if not rows:
        raise ValueError("no rows to score")
    cleaned_rows: list[dict[str, float]] = []
    for raw in rows:
        cleaned_rows.append({name: float(raw.get(name, 0.0)) for name in features})
    return pd.DataFrame(cleaned_rows, columns=features)


def _score_frame(state: AppState,
                 frame: pd.DataFrame,
                 explain: bool) -> list[PredictionResponse]:
    """Run the hybrid pipeline on ``frame`` and return one response per row.

    Args:
        state: Warmed application state.
        frame: Feature frame.
        explain: Whether to compute SHAP / n-gram attributions + narrative.

    Returns:
        List of :class:`PredictionResponse`, one per row.

    Raises:
        ModelError: If scoring fails.
        HybridError: If fusion fails.
    """
    features = list(state.feature_list)
    if not features:
        raise ModelError("feature list is empty")

    # 1. NLP predictions + probabilities.
    nlp_proba = _predict_with_nlp(state, frame, features)
    nlp_labels, nlp_families = _labels_from_proba(
        nlp_proba, state.nlp.classifier.classes, state.nlp.classifier.label_to_family,
    )

    # 2. ANN predictions (fallback to NLP if ANN unavailable).
    if state.ann is not None:
        ann_proba = state.ann.model.predict_proba(frame.to_numpy(dtype="float32"))
        ann_labels, ann_families = _labels_from_proba(
            ann_proba, state.ann.model.classes, {c: c for c in state.ann.model.classes},
        )
    else:
        ann_proba = nlp_proba
        ann_labels, ann_families = nlp_labels, nlp_families

    # 3. Choose the model with the higher mean confidence per row.
    probs_arr = np.asarray(nlp_proba, dtype="float64")
    ann_probs_arr = np.asarray(ann_proba, dtype="float64")
    if probs_arr.shape != ann_probs_arr.shape:
        # Keep NLP as the anchor when shapes differ.
        ann_probs_arr = probs_arr
        ann_labels, ann_families = nlp_labels, nlp_families

    best_proba = np.where(
        probs_arr.max(axis=1, keepdims=True) >= ann_probs_arr.max(axis=1, keepdims=True),
        probs_arr,
        ann_probs_arr,
    )
    chosen_labels = [
        nlp_labels[i] if probs_arr[i].max() >= ann_probs_arr[i].max() else ann_labels[i]
        for i in range(len(frame))
    ]
    chosen_families = [
        nlp_families[i] if probs_arr[i].max() >= ann_probs_arr[i].max() else ann_families[i]
        for i in range(len(frame))
    ]

    # 4. Anomaly scores.
    from src.hybrid.anomaly import score_anomalies

    try:
        anomaly = score_anomalies(state.anomaly_scorer, frame, features)
    except HybridError as exc:
        _LOG.warning("anomaly scoring failed", extra={"error": str(exc)})
        anomaly_scores = np.zeros(len(frame), dtype="float32")
    else:
        anomaly_scores = anomaly.scores

    # 5. Rules.
    try:
        rule_hits_raw = state.rules.evaluate(frame)
    except HybridError as exc:
        _LOG.warning("rule evaluation failed", extra={"error": str(exc)})
        rule_hits_raw = []
    rule_hits = [
        {
            "rule_id": hit.rule_id,
            "family": hit.family,
            "severity": hit.severity,
            "mask": hit.mask.to_numpy(),
        }
        for hit in rule_hits_raw
    ]

    # 6. Fusion.
    batch = fuse_batch(
        df=frame,
        rule_hits=rule_hits,
        anomaly_scores=anomaly_scores,
        probabilities=best_proba,
        predicted_labels=chosen_labels,
        predicted_families=chosen_families,
    )

    # 7. Optional explanations.
    attributions = [_empty_attributions() for _ in range(len(frame))]
    ngram_attributions = [[] for _ in range(len(frame))]
    narratives = [None for _ in range(len(frame))]
    if explain:
        attributions = _compute_attributions(state, frame, best_proba, chosen_labels)
        ngram_attributions = _compute_ngrams(state, frame)
        narratives = _compute_narratives(state, batch.verdicts, attributions, ngram_attributions)

    responses: list[PredictionResponse] = []
    for i, verdict in enumerate(batch.verdicts):
        responses.append(
            PredictionResponse(
                packet_label=verdict.packet_label,
                verdict=verdict.verdict,  # type: ignore[arg-type]
                risk_score=int(verdict.risk_score),
                breakdown=_layer_contribution(verdict.breakdown),
                family=verdict.family,  # type: ignore[arg-type]
                label=verdict.label,
                confidence=float(verdict.confidence),
                contributing_layers=list(verdict.contributing_layers),
                matched_rule_ids=list(verdict.matched_rule_ids),
                mitre_technique_ids=list(verdict.mitre_techniques),
                narrative=narratives[i],
                attributions=attributions[i],
                ngram_attribution=ngram_attributions[i],
            )
        )
    return responses


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _predict_with_nlp(state: AppState,
                      frame: pd.DataFrame,
                      features: list[str]) -> np.ndarray:
    """Return the NLP probability matrix for ``frame``.

    Args:
        state: Application state.
        frame: Feature frame.
        features: Active feature list.

    Returns:
        ``(n_rows, n_classes)`` probability matrix.

    Raises:
        ModelError: If the NLP model is missing or scoring fails.
    """
    if state.nlp is None:
        raise ModelError("NLP model is not available")
    try:
        tokens = state.nlp.flowlang.transform(frame[features])
        X = state.nlp.vectorizer.transform(tokens)
        prediction = state.nlp.classifier.predict(X)
        return np.asarray(prediction.probabilities, dtype="float64")
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"NLP scoring failed: {exc}") from exc


def _labels_from_proba(proba: np.ndarray,
                       classes: list[str],
                       label_to_family: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return the argmax labels and families for each row.

    Args:
        proba: Probability matrix.
        classes: Ordered class names.
        label_to_family: Mapping from canonical label to family.

    Returns:
        Tuple ``(labels, families)``.
    """
    if proba.size == 0:
        return [], []
    indices = np.argmax(proba, axis=1)
    labels = [str(classes[int(i)]) for i in indices]
    families = [label_to_family.get(label, "benign") for label in labels]
    return labels, families


def _layer_contribution(breakdown: RiskBreakdown) -> LayerContribution:
    """Convert a :class:`RiskBreakdown` to the API schema.

    Args:
        breakdown: The per-layer breakdown.

    Returns:
        A populated :class:`LayerContribution`.
    """
    return LayerContribution(
        rule_hit=float(breakdown.rule_hit),
        anomaly=float(breakdown.anomaly),
        model_confidence=float(breakdown.model_confidence),
        family_severity=float(breakdown.family_severity),
        weights={k: float(v) for k, v in breakdown.weights.items()},
        raw=float(breakdown.raw),
    )


def _empty_attributions() -> list[FeatureContribution]:
    """Return an empty attribution list.

    Returns:
        An empty list.
    """
    return []


def _compute_attributions(state: AppState,
                          frame: pd.DataFrame,
                          proba: np.ndarray,
                          labels: list[str]) -> list[list[FeatureContribution]]:
    """Compute SHAP attributions for every row (best-effort).

    Args:
        state: Application state.
        frame: Feature frame.
        proba: Model posterior matrix.
        labels: Predicted labels.

    Returns:
        List of lists of :class:`FeatureContribution`, one per row.
    """
    try:
        from src.explain.shap_explainer import build_explainer_for_model

        model = state.ann.model if state.ann is not None else state.nlp.classifier
        classes = (
            list(state.ann.model.classes) if state.ann is not None
            else list(state.nlp.classifier.classes)
        )
        background = frame.to_numpy(dtype="float32")
        if background.shape[0] < 2:
            import pyarrow.parquet as pq

            parquet = pq.ParquetFile(PATHS.data_processed / "val.parquet")
            batch = next(
                parquet.iter_batches(
                    batch_size=200,
                    columns=list(state.feature_list),
                )
            )
            background = batch.to_pandas().to_numpy(dtype="float32")
        explainer = build_explainer_for_model(
            model=model,
            feature_names=list(state.feature_list),
            class_names=classes,
            background=background,
        )
        explanations = explainer.explain(frame.to_numpy(dtype="float32"), top_k=15)
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("SHAP attribution failed", extra={"error": str(exc)})
        return [[] for _ in range(len(frame))]
    out: list[list[FeatureContribution]] = []
    for exp in explanations:
        out.append(
            [
                FeatureContribution(
                    feature=c.feature,
                    value=float(c.value),
                    shap_value=float(c.shap_value),
                )
                for c in exp.contributions
            ]
        )
    return out


def _compute_ngrams(state: AppState,
                    frame: pd.DataFrame) -> list[list[tuple[str, float]]]:
    """Compute FlowLang n-gram attributions (best-effort).

    Args:
        state: Application state.
        frame: Feature frame.

    Returns:
        List of token lists, one per row.
    """
    if state.nlp is None:
        return [[] for _ in range(len(frame))]
    try:
        from src.nlp.explain_ngrams import attribute_row

        tokens = state.nlp.flowlang.transform(frame[state.feature_list])
        X = state.nlp.vectorizer.transform(tokens)
        out: list[list[tuple[str, float]]] = []
        for i in range(X.shape[0]):
            attribution = attribute_row(
                state.nlp.vectorizer, state.nlp.classifier, X[i:i + 1], top_k=10,
            )
            out.append([(t, float(w)) for t, w in attribution.tokens])
        return out
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("n-gram attribution failed", extra={"error": str(exc)})
        return [[] for _ in range(len(frame))]


def _compute_narratives(state: AppState,
                        verdicts: list[Any],
                        attributions: list[list[FeatureContribution]],
                        ngrams: list[list[tuple[str, float]]]) -> list[Narrative | None]:
    """Build a narrative per verdict.

    Args:
        state: Application state.
        verdicts: The fused verdicts.
        attributions: SHAP attributions per row.
        ngrams: n-gram attributions per row.

    Returns:
        List of :class:`Narrative` (or ``None`` if generation failed).
    """
    try:
        from src.explain.narrative import build_narratives

        feature_contribs = [
            [
                {"feature": c.feature, "shap_value": c.shap_value, "value": c.value}
                for c in row
            ]
            for row in attributions
        ]
        narratives = build_narratives(
            verdicts, feature_contributions=feature_contribs, ngram_contributions=ngrams,
        )
        return [
            Narrative(
                summary=n.summary,
                why=n.why,
                response=n.response,
                mitigation_actions=list(n.mitigation_actions),
                mitre_technique_ids=list(n.mitre_technique_ids),
                mitre_tactics=list(n.mitre_tactics),
                packet_label=n.packet_label,
                full_text=n.full_text,
            )
            for n in narratives
        ]
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("narrative generation failed", extra={"error": str(exc)})
        return [None for _ in verdicts]