# FILE: api/routes/metrics.py
"""Metrics route: ``GET /metrics``.

Returns a summary of every model card persisted by the pipeline so the
dashboard and external consumers can display model performance without
reading the JSON files directly.

The route:

* reads each ``artifacts/reports/model_card_*.json``,
* extracts the fields the dashboard needs (name, version, family,
  aggregate metrics, latency, trained_at, intended_use),
* computes a ``best_per_metric`` mapping,
* returns a :class:`api.schemas.MetricsResponse`.

Synopsis objective served: §4.12 API — ``/metrics`` latest card.

Side effects: reads ``artifacts/reports/``. No writes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status

from api.deps import AppState, get_state, now_iso
from api.schemas import MetricsResponse, ModelCardSummary
from config.paths import PATHS, rel
from src.utils.io import read_json
from src.utils.logger import get_logger

_LOG = get_logger("api.routes.metrics")

router = APIRouter(prefix="/metrics", tags=["metrics"])


@router.get(
    "",
    response_model=MetricsResponse,
    summary="Latest model metrics across all cards",
)
def get_metrics(state: AppState = Depends(get_state)) -> MetricsResponse:
    """Return the aggregate model-metrics snapshot.

    Args:
        state: Current application state (unused; kept for consistency
            with the dependency graph).

    Returns:
        A populated :class:`MetricsResponse`.

    Raises:
        HTTPException: 500 if a model card cannot be read.
    """
    reports_dir = PATHS.artifacts_reports
    cards: list[ModelCardSummary] = []
    best: dict[str, tuple[float, str]] = {}

    if reports_dir.exists():
        for path in sorted(reports_dir.glob("model_card_*.json")):
            payload = _read_json_safe(path)
            if not payload:
                continue
            summary = _to_summary(payload)
            cards.append(summary)
            for metric, value in summary.metrics.items():
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                existing = best.get(metric)
                if existing is None or numeric > existing[0]:
                    best[metric] = (numeric, summary.name)

    return MetricsResponse(
        generated_at=now_iso(),
        models=cards,
        best_per_metric={metric: name for metric, (_, name) in best.items()},
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _read_json_safe(path: Path) -> dict[str, Any]:
    """Read a JSON file and return an empty dict on failure.

    Args:
        path: Absolute path.

    Returns:
        Parsed payload or ``{}``.
    """
    try:
        payload = read_json(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading model card", extra={"path": rel(path), "error": str(exc)})
        return {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _to_summary(payload: dict[str, Any]) -> ModelCardSummary:
    """Convert a model-card payload into the API summary schema.

    Args:
        payload: Parsed model card dict.

    Returns:
        A :class:`ModelCardSummary`.
    """
    metrics_raw = payload.get("metrics") or {}
    latency_raw = payload.get("latency") or {}
    return ModelCardSummary(
        name=str(payload.get("name", "")),
        version=str(payload.get("version", "")),
        family=str(payload.get("family", "")),
        metrics={
            str(k): float(v)
            for k, v in metrics_raw.items()
            if _is_number(v)
        },
        latency={
            str(k): float(v)
            for k, v in latency_raw.items()
            if _is_number(v)
        },
        trained_at=str(payload.get("trained_at", "")),
        intended_use=str(payload.get("intended_use", ""))[:400],
    )


def _is_number(value: Any) -> bool:
    """Return ``True`` if ``value`` is a finite number.

    Args:
        value: Any value.

    Returns:
        Boolean flag.
    """
    try:
        import math

        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False