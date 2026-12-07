# FILE: api/main.py
"""FastAPI application assembly.

Wires together:

* all routers (``/predict``, ``/explain``, ``/metrics``, ``/health``),
* the three middlewares (request-id, rate limit, access log),
* CORS for the Streamlit dashboard only (per ``config/config.yaml``),
* startup/shutdown lifecycle that calls :func:`api.deps.warmup`,
* structured exception handlers that emit :class:`api.schemas.ErrorResponse`
  for every error path (validation, 404, custom exceptions, unexpected).

The entrypoint is the ``app`` object (importable as ``api.main:app``),
so ``uvicorn api.main:app`` works out of the box. A ``__main__`` block
runs uvicorn in dev mode for convenience.

Synopsis objective served: §4.12 API — assembly, CORS, lifecycle.

Side effects: on startup, warms the models. On shutdown, resets state.
"""

from __future__ import annotations

import datetime as _dt
import logging
import sys

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import deps
from api.middleware import (
    AccessLogMiddleware,
    RateLimitMiddleware,
    RequestIdMiddleware,
)
from api.routes import explain as explain_routes
from api.routes import health as health_routes
from api.routes import metrics as metrics_routes
from api.routes import predict as predict_routes
from config.paths import PATHS
from src.utils.io import load_config
from src.utils.logger import configure_root, get_logger
from src.utils.validate import CedaError

_LOG = get_logger("api.main")


# --------------------------------------------------------------------------- #
# App factory
# --------------------------------------------------------------------------- #
def create_app() -> FastAPI:
    """Build and return the FastAPI application.

    Returns:
        Configured :class:`FastAPI` instance.
    """
    try:
        cfg = load_config()
    except Exception:  # noqa: BLE001
        cfg = {}
    api_cfg = cfg.get("api", {}) or {}
    cors_origins = list(api_cfg.get("cors_origins", ["http://localhost:8501"]))
    rate_limit = int(api_cfg.get("rate_limit_per_min", 120))

    app = FastAPI(
        title="CybersecurityEDA",
        description=(
            "Exploratory Data Analysis of Cyber Attacks, Network Traffic & "
            "Behavioral Patterns — inference API."
        ),
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    # --- Middleware ------------------------------------------------------- #
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id"],
    )
    app.add_middleware(AccessLogMiddleware)
    app.add_middleware(RateLimitMiddleware, limit=rate_limit, window_seconds=60.0)
    app.add_middleware(RequestIdMiddleware)

    # --- Routers ---------------------------------------------------------- #
    app.include_router(predict_routes.router)
    app.include_router(explain_routes.router)
    app.include_router(metrics_routes.router)
    app.include_router(health_routes.router)

    # --- Exception handlers ---------------------------------------------- #
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(StarletteHTTPException, _handle_http_error)
    app.add_exception_handler(CedaError, _handle_project_error)
    app.add_exception_handler(Exception, _handle_unexpected)

    # --- Lifecycle -------------------------------------------------------- #
    @app.on_event("startup")
    def _on_startup() -> None:
        configure_root("INFO")
        _LOG.info("api startup", extra={"cors_origins": cors_origins, "rate_limit": rate_limit})
        try:
            deps.warmup()
        except Exception as exc:  # noqa: BLE001
            _LOG.exception("warmup failed")
            # Do not abort the app — the /health endpoint will report degraded.

    @app.on_event("shutdown")
    def _on_shutdown() -> None:
        _LOG.info("api shutdown")
        deps.reset_state()

    # --- Root ------------------------------------------------------------- #
    @app.get("/", include_in_schema=False)
    def _root() -> dict[str, str]:
        return {
            "name": "CybersecurityEDA",
            "version": "0.1.0",
            "docs": "/docs",
            "health": "/health",
        }

    return app


# --------------------------------------------------------------------------- #
# Exception handlers
# --------------------------------------------------------------------------- #
def _handle_validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return a 422 response with the standard error envelope.

    Args:
        request: The incoming request.
        exc: The validation error.

    Returns:
        The JSON error response.
    """
    request_id = getattr(request.state, "request_id", "")
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={
            "error": "validation_error",
            "message": "request body failed validation",
            "request_id": request_id,
            "details": {"errors": exc.errors()},
        },
    )


def _handle_http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    """Return a response with the standard error envelope for HTTP errors.

    Args:
        request: The incoming request.
        exc: The HTTP error.

    Returns:
        The JSON error response.
    """
    request_id = getattr(request.state, "request_id", "")
    detail = exc.detail
    if isinstance(detail, dict) and "error" in detail:
        content = {
            "error": str(detail.get("error", "http_error")),
            "message": str(detail.get("message", "")),
            "request_id": request_id,
            "details": detail,
        }
    else:
        content = {
            "error": "http_error",
            "message": str(detail) if detail is not None else "",
            "request_id": request_id,
            "details": {},
        }
    return JSONResponse(status_code=exc.status_code, content=content)


def _handle_project_error(request: Request, exc: CedaError) -> JSONResponse:
    """Return a 500 with the standard envelope for project errors.

    Args:
        request: The incoming request.
        exc: The project exception.

    Returns:
        The JSON error response.
    """
    request_id = getattr(request.state, "request_id", "")
    _LOG.error(
        "project error",
        extra={"error": str(exc), "type": type(exc).__name__, "request_id": request_id},
    )
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": type(exc).__name__,
            "message": str(exc),
            "request_id": request_id,
            "details": {},
        },
    )


def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
    """Return a 500 with the standard envelope for unexpected exceptions.

    Args:
        request: The incoming request.
        exc: The exception.

    Returns:
        The JSON error response.
    """
    request_id = getattr(request.state, "request_id", "")
    _LOG.exception("unexpected error", extra={"request_id": request_id})
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "internal_error",
            "message": "an unexpected error occurred",
            "request_id": request_id,
            "details": {},
        },
    )


# --------------------------------------------------------------------------- #
# Module-level app
# --------------------------------------------------------------------------- #
app = create_app()


# --------------------------------------------------------------------------- #
# Dev entrypoint
# --------------------------------------------------------------------------- #
def _main() -> int:
    """Run the app with uvicorn in dev mode.

    Returns:
        Exit code (0 on success).
    """
    try:
        import uvicorn
    except ImportError:  # pragma: no cover
        print("uvicorn is not installed; run `pip install uvicorn[standard]`")
        return 1
    from src.utils.io import load_config

    cfg = load_config()
    api_cfg = cfg.get("api", {}) or {}
    host = str(api_cfg.get("host", "0.0.0.0"))
    port = int(api_cfg.get("port", 8000))
    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    uvicorn.run("api.main:app", host=host, port=port, reload=False, log_level="info")
    return 0


if __name__ == "__main__":
    sys.exit(_main())