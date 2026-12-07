# FILE: api/routes/health.py
"""Health route: ``GET /health``.

Reports:

* whether the API is warm (all required models loaded),
* the active version of every model,
* the active feature-set version,
* process uptime,
* any warmup errors.

The endpoint is intentionally un-authenticated and exempt from rate
limiting so upstream probes can poll it without cost.

Synopsis objective served: §4.12 API — ``/health`` returns model
versions + warmup state.

Side effects: none (reads the current state).
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from api.deps import AppState, get_state
from api.schemas import HealthResponse

router = APIRouter(prefix="/health", tags=["health"])


@router.get(
    "",
    response_model=HealthResponse,
    summary="Service health and model-version summary",
)
def get_health(state: AppState = Depends(get_state)) -> HealthResponse:
    """Return the current health of the service.

    Args:
        state: Current application state.

    Returns:
        A populated :class:`HealthResponse`.
    """
    return HealthResponse(
        status="ok" if state.warm else "degraded",
        version="0.1.0",
        warm=bool(state.warm),
        loaded_models=state.loaded_models(),
        feature_version=state.feature_version,
        uptime_seconds=float(state.uptime_seconds()),
    )


@router.get(
    "/ready",
    summary="Readiness probe — 200 only when models are warm",
)
def readiness(state: AppState = Depends(get_state)) -> dict[str, object]:
    """Return ``{"ready": True}`` when warm, otherwise ``{"ready": False}``.

    This endpoint is intended for Kubernetes / compose readiness probes
    that only care about "can I route traffic?". It always returns
    HTTP 200 so probes do not restart the container on a transient
    degraded state; the ``ready`` field carries the boolean.

    Args:
        state: Current application state.

    Returns:
        Dict with ``ready`` and ``errors``.
    """
    return {
        "ready": bool(state.warm),
        "errors": list(state.errors),
    }