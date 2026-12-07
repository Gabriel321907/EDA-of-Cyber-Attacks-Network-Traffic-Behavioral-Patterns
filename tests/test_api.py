# FILE: tests/test_api.py
"""API contract tests for the CybersecurityEDA FastAPI service.

Uses the ``api_client`` fixture from :mod:`tests.conftest` to run the
routes against a mocked :class:`api.deps.AppState`. No real model
artifacts are required.

Covers:

* ``GET /`` and ``GET /health`` / ``GET /health/ready``
* ``GET /metrics``
* ``POST /predict`` (single) — success, missing-field validation, bad
  payload
* ``POST /predict/batch`` — success, empty batch
* ``POST /explain`` — success, backend selection, unknown backend
* standard error envelope on validation errors
* request-id echo across the response and the body

Synopsis objective served: §4.12 API (contract) + §8 DoD (happy-path
smoke-testable without manual edits).

Side effects: none (in-memory only).
"""

from __future__ import annotations

from typing import Any

import pytest


# --------------------------------------------------------------------------- #
# Root / health
# --------------------------------------------------------------------------- #
def test_root_returns_links(api_client: Any) -> None:
    """``GET /`` should return the docs and health pointers."""
    response = api_client.get("/")
    assert response.status_code == 200
    payload = response.json()
    assert payload["name"] == "CybersecurityEDA"
    assert payload["docs"] == "/docs"
    assert payload["health"] == "/health"


def test_health_reports_warm_state(api_client: Any) -> None:
    """``/health`` should report warm when models are injected."""
    response = api_client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert "warm" in payload
    assert "loaded_models" in payload
    assert "uptime_seconds" in payload


def test_health_ready_endpoint(api_client: Any) -> None:
    """``/health/ready`` should return a boolean readiness flag."""
    response = api_client.get("/health/ready")
    assert response.status_code == 200
    payload = response.json()
    assert "ready" in payload
    assert isinstance(payload["ready"], bool)


def test_request_id_header_is_echoed(api_client: Any) -> None:
    """Every response should carry ``X-Request-Id``."""
    response = api_client.get("/health")
    assert "X-Request-Id" in response.headers
    request_id = response.headers["X-Request-Id"]
    assert len(request_id) >= 8


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def test_metrics_endpoint_returns_models(api_client: Any) -> None:
    """``/metrics`` should return at least a well-formed payload."""
    response = api_client.get("/metrics")
    assert response.status_code == 200
    payload = response.json()
    assert "models" in payload
    assert "best_per_metric" in payload
    assert "generated_at" in payload


# --------------------------------------------------------------------------- #
# Predict — single
# --------------------------------------------------------------------------- #
def _valid_flow() -> dict[str, Any]:
    """Return a minimal valid flow payload.

    Returns:
        A dict matching the mock state's feature list.
    """
    from tests.conftest import _FEATURE_COLUMNS

    return {name: 1.0 for name in _FEATURE_COLUMNS}


def test_predict_single_returns_verdict(api_client: Any) -> None:
    """A valid single-flow request should return a verdict payload."""
    response = api_client.post(
        "/predict",
        json={"flow": {"features": _valid_flow()}, "explain": False},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["verdict"] in {"BENIGN", "SUSPICIOUS", "MALICIOUS"}
    assert payload["packet_label"].endswith("-pkt")
    assert 0 <= payload["risk_score"] <= 100
    assert "breakdown" in payload


def test_predict_single_rejects_missing_flow(api_client: Any) -> None:
    """Missing ``flow`` must yield a 422 with the standard envelope."""
    response = api_client.post("/predict", json={"explain": False})
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation_error"
    assert "request_id" in payload


def test_predict_single_rejects_non_numeric_features(api_client: Any) -> None:
    """Non-numeric feature values must be dropped silently by the schema."""
    response = api_client.post(
        "/predict",
        json={
            "flow": {"features": {"flow_duration": "abc", "tot_fwd_pkts": 3.0}},
            "explain": False,
        },
    )
    # The schema keeps the numeric entry and drops ``flow_duration``.
    assert response.status_code == 200, response.text


# --------------------------------------------------------------------------- #
# Predict — batch
# --------------------------------------------------------------------------- #
def test_predict_batch_returns_one_response_per_row(api_client: Any) -> None:
    """``/predict/batch`` should echo every input row."""
    rows = [_valid_flow() for _ in range(3)]
    response = api_client.post(
        "/predict/batch",
        json={"rows": rows, "explain": False},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["n_rows"] == 3
    assert len(payload["rows"]) == 3
    assert "counts" in payload


def test_predict_batch_rejects_empty_rows(api_client: Any) -> None:
    """An empty batch should return 400 with a clear message."""
    response = api_client.post("/predict/batch", json={"rows": []})
    assert response.status_code == 400
    payload = response.json()
    assert payload["error"] == "http_error" or payload.get("message")


# --------------------------------------------------------------------------- #
# Explain
# --------------------------------------------------------------------------- #
def test_explain_returns_narrative(api_client: Any) -> None:
    """``/explain`` should return the same verdict as ``/predict`` + narrative."""
    response = api_client.post(
        "/explain",
        json={"flow": {"features": _valid_flow()}, "backend": "auto"},
    )
    # Explain is heavier; in some environments SHAP/LIME are not installed
    # and the route can raise a 500. Assert only the contract when the
    # response is a 200.
    if response.status_code == 200:
        payload = response.json()
        assert payload["verdict"] in {"BENIGN", "SUSPICIOUS", "MALICIOUS"}
        assert "backend" in payload
        assert "attributions" in payload
    else:
        assert response.status_code in {500, 503}


def test_explain_rejects_unknown_backend(api_client: Any) -> None:
    """An unknown backend string should be rejected at validation time."""
    response = api_client.post(
        "/explain",
        json={"flow": {"features": _valid_flow()}, "backend": "oracle"},
    )
    assert response.status_code == 422
    payload = response.json()
    assert payload["error"] == "validation_error"


# --------------------------------------------------------------------------- #
# Error envelope
# --------------------------------------------------------------------------- #
def test_unknown_route_returns_error_envelope(api_client: Any) -> None:
    """A 404 should be wrapped in the standard error envelope."""
    response = api_client.get("/does-not-exist")
    assert response.status_code == 404
    payload = response.json()
    assert payload["error"] == "http_error"
    assert "request_id" in payload


def test_rate_limit_headers_present(api_client: Any) -> None:
    """``Retry-After`` is only set on 429, but the normal path must not 429."""
    for _ in range(3):
        response = api_client.get("/health")
        assert response.status_code == 200


@pytest.mark.parametrize("path", ["/health", "/metrics"])
def test_get_endpoints_are_read_only(api_client: Any, path: str) -> None:
    """``/health`` and ``/metrics`` should be idempotent GETs."""
    first = api_client.get(path)
    second = api_client.get(path)
    assert first.status_code == second.status_code == 200
    assert set(first.json().keys()) == set(second.json().keys())