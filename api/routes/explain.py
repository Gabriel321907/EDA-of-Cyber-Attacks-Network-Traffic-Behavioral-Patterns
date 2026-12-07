# FILE: api/routes/explain.py
"""Explanation route: ``POST /explain``.

Runs the hybrid pipeline on a single flow and returns the feature
attributions (SHAP or LIME), the top FlowLang n-gram contributions, and
a full narrative. The response deliberately mirrors
:class:`api.schemas.PredictResponse`'s ``attributions`` and
``narrative`` fields so the dashboard can use either endpoint
interchangeably.

If the requested backend cannot be constructed (e.g. LIME not installed),
the route falls back to ``auto`` and records the actual backend used.

Synopsis objective served: §4.12 API — ``/explain``; §4.9 Explain.

Side effects: none (request-scoped computation).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, status

from api.deps import AppState, require_features, require_warm
from api.schemas import (
    ExplainRequest,
    ExplainResponse,
    FeatureContribution,
    Narrative,
)
from src.utils.logger import get_logger
from src.utils.validate import ExplainError, ModelError

_LOG = get_logger("api.routes.explain")

router = APIRouter(prefix="/explain", tags=["explain"])


@router.post(
    "",
    response_model=ExplainResponse,
    summary="Explain a single flow prediction",
)
def explain_single(request: ExplainRequest,
                   state: AppState = Depends(require_warm),
                   features: list[str] = Depends(require_features)) -> ExplainResponse:
    """Explain a single flow.

    Args:
        request: Explanation request.
        state: Warmed application state.
        features: Active feature list.

    Returns:
        A populated :class:`ExplainResponse`.

    Raises:
        HTTPException: 400 for bad payloads, 503 for missing models,
            500 for unexpected failures.
    """
    try:
        frame = pd.DataFrame(
            [{name: float(request.flow.features.get(name, 0.0)) for name in features}],
            columns=features,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "bad_request", "message": str(exc)},
        ) from exc

    try:
        verdict_payload, attributions, ngrams, narrative, backend_used = _explain_row(
            state, frame, backend=request.backend, top_k=int(request.top_k),
        )
    except (ModelError, ExplainError) as exc:
        _LOG.error("explanation failed", extra={"error": str(exc)})
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "explanation_failed", "message": str(exc)},
        ) from exc
    return ExplainResponse(
        verdict=verdict_payload,  # type: ignore[arg-type]
        backend=backend_used,
        attributions=attributions,
        ngram_attribution=ngrams,
        narrative=narrative,
    )


# --------------------------------------------------------------------------- #
# Core
# --------------------------------------------------------------------------- #
def _explain_row(state: AppState,
                 frame: pd.DataFrame,
                 backend: str,
                 top_k: int) -> tuple[str, list[FeatureContribution],
                                      list[tuple[str, float]], Narrative | None, str]:
    """Explain one row, returning every output the route needs.

    Args:
        state: Warmed application state.
        frame: Single-row feature frame.
        backend: ``"shap"``, ``"lime"`` or ``"auto"``.
        top_k: Number of attributions to return.

    Returns:
        Tuple ``(verdict, attributions, ngrams, narrative, backend_used)``.

    Raises:
        ModelError: If the hybrid pipeline fails.
        ExplainError: If attribution fails and cannot be recovered.
    """
    # 1. Reuse the prediction route's core scoring to obtain the verdict.
    from api.routes.predict import _score_frame

    try:
        prediction = _score_frame(state, frame, explain=False)[0]
    except (ModelError, Exception) as exc:  # noqa: BLE001
        raise ModelError(f"prediction failed: {exc}") from exc

    # 2. Model + classes chosen for attribution.
    if state.ann is not None:
        model = state.ann.model
        classes = list(state.ann.model.classes)
    elif state.nlp is not None:
        model = state.nlp.classifier
        classes = list(state.nlp.classifier.classes)
    else:
        raise ModelError("no model available for explanation")

    background = _background_for(state, frame)
    attributions: list[FeatureContribution] = []
    backend_used = "none"

    # 3. SHAP.
    if backend in ("auto", "shap"):
        try:
            from src.explain.shap_explainer import build_explainer_for_model

            explainer = build_explainer_for_model(
                model=model,
                feature_names=list(state.feature_list),
                class_names=classes,
                background=background,
            )
            shap_explanations = explainer.explain(
                frame.to_numpy(dtype="float32"), top_k=int(top_k),
            )
            if shap_explanations:
                attributions = [
                    FeatureContribution(
                        feature=c.feature,
                        value=float(c.value),
                        shap_value=float(c.shap_value),
                    )
                    for c in shap_explanations[0].contributions
                ]
                backend_used = "shap"
        except ExplainError as exc:
            if backend == "shap":
                raise
            _LOG.warning("SHAP backend failed, falling back", extra={"error": str(exc)})

    # 4. LIME fallback / explicit request.
    if backend == "lime" or (backend == "auto" and not attributions):
        try:
            from src.explain.lime_explainer import build_lime_for_model

            explainer = build_lime_for_model(
                model=model,
                feature_names=list(state.feature_list),
                background=background,
                class_names=classes,
            )
            lime_explanations = explainer.explain(
                frame.to_numpy(dtype="float32"), top_k=int(top_k),
            )
            if lime_explanations:
                attributions = [
                    FeatureContribution(
                        feature=c.feature,
                        value=float(c.value),
                        weight=float(c.weight),
                    )
                    for c in lime_explanations[0].contributions
                ]
                backend_used = "lime"
        except ExplainError as exc:
            if backend == "lime":
                raise
            _LOG.warning("LIME backend failed", extra={"error": str(exc)})

    # 5. n-gram attribution for the NLP model.
    ngrams: list[tuple[str, float]] = []
    if state.nlp is not None:
        try:
            from src.nlp.explain_ngrams import attribute_row

            tokens = state.nlp.flowlang.transform(frame[state.feature_list])
            X = state.nlp.vectorizer.transform(tokens)
            attribution = attribute_row(
                state.nlp.vectorizer, state.nlp.classifier, X[0:1], top_k=int(top_k),
            )
            ngrams = [(t, float(w)) for t, w in attribution.tokens]
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("n-gram attribution failed", extra={"error": str(exc)})

    # 6. Narrative.
    narrative: Narrative | None = None
    try:
        from src.explain.narrative import build_narrative
        from src.hybrid.fusion import fuse_one

        rule_hits = [
            {
                "rule_id": hit.rule_id,
                "family": hit.family,
                "severity": hit.severity,
                "mask": hit.mask.to_numpy(),
            }
            for hit in state.rules.evaluate(frame)
        ]
        anomaly_score = 0.0
        try:
            from src.hybrid.anomaly import score_anomalies

            anomaly = score_anomalies(state.anomaly_scorer, frame, state.feature_list)
            if anomaly.scores.size:
                anomaly_score = float(anomaly.scores[0])
        except Exception:  # noqa: BLE001
            pass
        proba_row = _proba_for_row(state, frame)
        verdict = fuse_one(
            row=frame.iloc[0].to_dict(),
            rule_hits=rule_hits,
            anomaly_score=anomaly_score,
            probabilities=proba_row,
            predicted_label=prediction.label,
            predicted_family=prediction.family,
        )
        feature_contribs = [
            {"feature": c.feature, "shap_value": c.shap_value, "value": c.value}
            for c in attributions
        ]
        n = build_narrative(
            verdict, feature_contributions=feature_contribs, ngram_contributions=ngrams,
        )
        narrative = Narrative(
            summary=n.summary,
            why=n.why,
            response=n.response,
            mitigation_actions=list(n.mitigation_actions),
            mitre_technique_ids=list(n.mitre_technique_ids),
            mitre_tactics=list(n.mitre_tactics),
            packet_label=n.packet_label,
            full_text=n.full_text,
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("narrative generation failed", extra={"error": str(exc)})

    return prediction.verdict, attributions, ngrams, narrative, backend_used


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _background_for(state: AppState, frame: pd.DataFrame) -> np.ndarray:
    """Return a background sample for SHAP / LIME.

    The background is the training frame's first ``kernel_max_samples``
    rows. When not available, we use the single incoming row repeated so
    the explainers do not fail.

    Args:
        state: Application state.
        frame: Incoming frame (used as fallback).

    Returns:
        ``(n_bg, n_features)`` float array.
    """
    try:
        from config.paths import PATHS

        train_path = PATHS.data_processed / "train.parquet"
        if train_path.exists():
            import pandas as pd_local

            train = pd_local.read_parquet(
                train_path, columns=list(state.feature_list),
            ).head(200)
            if not train.empty:
                return train.astype("float32").fillna(0.0).to_numpy()
    except Exception:  # noqa: BLE001
        pass
    return frame.to_numpy(dtype="float32")


def _proba_for_row(state: AppState, frame: pd.DataFrame) -> np.ndarray:
    """Return a ``(1, n_classes)`` probability matrix for one row.

    Args:
        state: Application state.
        frame: Single-row feature frame.

    Returns:
        Probability matrix. Falls back to a uniform distribution when no
        model is available.
    """
    if state.ann is not None:
        try:
            return state.ann.model.predict_proba(frame.to_numpy(dtype="float32"))
        except Exception:  # noqa: BLE001
            pass
    if state.nlp is not None:
        try:
            tokens = state.nlp.flowlang.transform(frame[state.feature_list])
            X = state.nlp.vectorizer.transform(tokens)
            prediction = state.nlp.classifier.predict(X)
            return np.asarray(prediction.probabilities, dtype="float64")
        except Exception:  # noqa: BLE001
            pass
    return np.full((1, 2), 0.5, dtype="float64")