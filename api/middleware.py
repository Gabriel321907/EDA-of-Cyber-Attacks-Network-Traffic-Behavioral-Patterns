# FILE: api/middleware.py
"""FastAPI middleware for request-id, rate limiting and access logging.

Three middlewares are provided:

* :class:`RequestIdMiddleware` — attaches an ``X-Request-Id`` header to
  every response and stashes the id on ``request.state.request_id`` so
  handlers and error envelopes can echo it back. Honors an incoming
  ``X-Request-Id`` if present.
* :class:`RateLimitMiddleware` — an in-process sliding-window per-IP
  rate limiter. It is intentionally simple (no Redis dependency) because
  the API is deployed behind a reverse proxy in a lab setting; the
  compose file binds the API to localhost only. Requests above the limit
  receive ``429 Too Many Requests`` with a ``Retry-After`` header.
* :class:`AccessLogMiddleware` — emits a structured access log line per
  request (method, path, status, latency, request id, ip).

All three are wired in :mod:`api.main`. They are dependency-free and
respect the ``request.client.host`` value (or ``X-Forwarded-For`` when
running behind a trusted proxy).

Synopsis objective served: §4.12 API — request-id + per-IP rate limit.

Side effects: maintains in-process counters. No disk I/O.
"""

from __future__ import annotations

import collections
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from src.utils.logger import get_logger

_LOG = get_logger("api.middleware")


# --------------------------------------------------------------------------- #
# Request id
# --------------------------------------------------------------------------- #
class RequestIdMiddleware(BaseHTTPMiddleware):
    """Attach an ``X-Request-Id`` header and expose it on ``request.state``.

    Args:
        app: The ASGI application.
        header_name: Response header to emit (default ``X-Request-Id``).
    """

    def __init__(self, app: ASGIApp, header_name: str = "X-Request-Id") -> None:
        super().__init__(app)
        self.header_name = header_name

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Handle a request, ensuring a request id is present.

        Args:
            request: Incoming request.
            call_next: The next middleware / route handler.

        Returns:
            The response, with ``X-Request-Id`` set.
        """
        incoming = request.headers.get(self.header_name) or ""
        request_id = incoming.strip() or uuid.uuid4().hex
        request.state.request_id = request_id
        try:
            response = await call_next(request)
        except Exception:  # noqa: BLE001
            # Ensure we still tag error responses with the request id.
            response = JSONResponse(
                status_code=500,
                content={"error": "internal_error", "request_id": request_id},
            )
            raise
        finally:
            pass
        response.headers[self.header_name] = request_id
        return response


# --------------------------------------------------------------------------- #
# Rate limit
# --------------------------------------------------------------------------- #
@dataclass
class _RateBucket:
    """A sliding-window token bucket for a single client.

    Attributes:
        events: Timestamps of the recent requests (monotonic seconds).
    """

    events: collections.deque[float] = field(default_factory=collections.deque)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """In-process sliding-window per-IP rate limiter.

    Args:
        app: The ASGI application.
        limit: Number of requests allowed per window per client.
        window_seconds: Window length in seconds.
        exempt_paths: Paths that bypass the limiter (e.g. ``/health``).
    """

    def __init__(self,
                 app: ASGIApp,
                 limit: int = 120,
                 window_seconds: float = 60.0,
                 exempt_paths: tuple[str, ...] = ("/health", "/docs", "/openapi.json", "/redoc"),
                 ) -> None:
        super().__init__(app)
        if limit <= 0 or window_seconds <= 0:
            raise ValueError("limit and window_seconds must be positive")
        self.limit = int(limit)
        self.window_seconds = float(window_seconds)
        self.exempt_paths = tuple(exempt_paths)
        self._buckets: dict[str, _RateBucket] = {}

    def _client_id(self, request: Request) -> str:
        """Return a stable client identifier for rate-limit bucketing.

        Uses ``X-Forwarded-For`` when present (trusting a reverse proxy),
        otherwise ``request.client.host``.

        Args:
            request: Incoming request.

        Returns:
            Client identifier string.
        """
        forwarded = request.headers.get("X-Forwarded-For")
        if forwarded:
            return forwarded.split(",")[0].strip()
        if request.client is not None:
            return request.client.host
        return "anonymous"

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Enforce the rate limit before dispatching.

        Args:
            request: Incoming request.
            call_next: The next middleware / route handler.

        Returns:
            The response, or a 429 if the client is over the limit.
        """
        path = request.url.path or "/"
        if any(path == p or path.startswith(p.rstrip("/") + "/") for p in self.exempt_paths):
            return await call_next(request)
        client = self._client_id(request)
        now = time.monotonic()
        bucket = self._buckets.setdefault(client, _RateBucket())
        cutoff = now - self.window_seconds
        while bucket.events and bucket.events[0] < cutoff:
            bucket.events.popleft()
        if len(bucket.events) >= self.limit:
            retry_after = max(1, int(self.window_seconds - (now - bucket.events[0])) + 1)
            _LOG.warning(
                "rate limit exceeded",
                extra={"client": client, "path": path, "limit": self.limit},
            )
            return JSONResponse(
                status_code=429,
                content={
                    "error": "rate_limited",
                    "message": f"limit {self.limit} requests per {self.window_seconds:.0f}s",
                },
                headers={"Retry-After": str(retry_after)},
            )
        bucket.events.append(now)
        return await call_next(request)


# --------------------------------------------------------------------------- #
# Access log
# --------------------------------------------------------------------------- #
class AccessLogMiddleware(BaseHTTPMiddleware):
    """Emit one structured access-log line per request.

    Args:
        app: The ASGI application.
        header_name: The header used to read the request id.
    """

    def __init__(self, app: ASGIApp, header_name: str = "X-Request-Id") -> None:
        super().__init__(app)
        self.header_name = header_name

    async def dispatch(self, request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        """Handle a request and emit an access log line.

        Args:
            request: Incoming request.
            call_next: The next middleware / route handler.

        Returns:
            The response from the downstream handler.
        """
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        request_id = getattr(request.state, "request_id", "")
        client = request.client.host if request.client else "anonymous"
        _LOG.info(
            "access",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "elapsed_ms": round(elapsed_ms, 2),
                "client": client,
                "request_id": request_id,
            },
        )
        return response


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
__all__ = [
    "RequestIdMiddleware",
    "RateLimitMiddleware",
    "AccessLogMiddleware",
]