# FILE: src/utils/timer.py
"""Timing utilities for CybersecurityEDA.

Provides a lightweight :class:`Timer` context manager, a :func:`timed`
decorator, and helpers to compute latency percentiles from lists of
durations. Used across ingestion, training and evaluation to log wall-clock
costs consistently and to populate the ``inference latency p50/p95`` fields
in the model-card artifacts (synopsis §4.10).

Synopsis objective served: reproducibility/observability and the latency
portion of the evaluation report.

Side effects: none (pure measurement). Logging is delegated to the caller.
"""

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Final, ParamSpec, Sequence, TypeVar

_P = ParamSpec("_P")
_R = TypeVar("_R")


# --------------------------------------------------------------------------- #
# Low-level
# --------------------------------------------------------------------------- #
def now() -> float:
    """Return a monotonic high-resolution timestamp in seconds.

    Returns:
        Seconds from an arbitrary epoch, suitable only for differences.
    """
    return time.perf_counter()


# --------------------------------------------------------------------------- #
# Context manager
# --------------------------------------------------------------------------- #
@dataclass
class Timer:
    """Context manager that records elapsed wall-clock time.

    Example:
        >>> with Timer("cleaner") as t:
        ...     do_work()
        >>> t.elapsed
        0.4123...

    Attributes:
        label: Human label used by callers when logging ``elapsed``.
        start: Monotonic start time (populated on ``__enter__``).
        end: Monotonic end time (populated on ``__exit__``).
        elapsed: Difference ``end - start`` in seconds; ``None`` until exit.
    """

    label: str = "timer"
    start: float | None = field(default=None, init=False)
    end: float | None = field(default=None, init=False)
    elapsed: float | None = field(default=None, init=False)

    def __enter__(self) -> "Timer":
        """Record the start timestamp and return ``self``.

        Returns:
            This timer instance.
        """
        self.start = now()
        return self

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc_val: BaseException | None,
                 exc_tb: Any) -> None:
        """Record the end timestamp and elapsed duration.

        Args:
            exc_type: Exception class if an exception escaped the block.
            exc_val: Exception instance if any.
            exc_tb: Traceback if any.

        Side effects:
            Populates ``end`` and ``elapsed``. Exceptions propagate
            unchanged.
        """
        self.end = now()
        self.start = self.start if self.start is not None else self.end
        self.elapsed = self.end - self.start


# --------------------------------------------------------------------------- #
# Decorator
# --------------------------------------------------------------------------- #
def timed(label: str | None = None,
          sink: dict[str, float] | None = None) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Decorator that measures a function's wall-clock time.

    Args:
        label: Name used in the timing record. Defaults to
            ``f"{func.__module__}.{func.__qualname__}"``.
        sink: Optional dict to write ``{label: elapsed_seconds}`` into.
            Useful when accumulating timings across a pipeline run.

    Returns:
        A wrapped function with the same signature. The wrapper records the
        elapsed seconds under ``__last_elapsed__`` on the returned callable
        so ad-hoc inspection is possible without modifying signatures.
    """

    def decorator(func: Callable[_P, _R]) -> Callable[_P, _R]:
        name = label or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            t0 = now()
            try:
                return func(*args, **kwargs)
            finally:
                elapsed = now() - t0
                if sink is not None:
                    sink[name] = elapsed
                setattr(wrapper, "__last_elapsed__", elapsed)

        return wrapper

    return decorator


# --------------------------------------------------------------------------- #
# Percentiles
# --------------------------------------------------------------------------- #
def percentile(samples: Sequence[float], p: float) -> float:
    """Return the ``p``-th percentile of ``samples`` (linear interpolation).

    Args:
        samples: Sequence of non-negative durations in seconds.
        p: Percentile in ``[0, 100]``.

    Returns:
        The interpolated percentile. ``0.0`` if ``samples`` is empty.

    Raises:
        ValueError: If ``p`` is outside ``[0, 100]``.
    """
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"percentile must be in [0, 100]; got {p}")
    if not samples:
        return 0.0
    ordered = sorted(samples)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (p / 100.0) * (len(ordered) - 1)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    frac = rank - lower
    return float(ordered[lower]) * (1.0 - frac) + float(ordered[upper]) * frac


@dataclass(frozen=True)
class LatencySummary:
    """Aggregated latency statistics.

    Attributes:
        n: Number of samples.
        p50: Median latency (seconds).
        p95: 95th percentile latency (seconds).
        p99: 99th percentile latency (seconds).
        mean: Mean latency (seconds).
        max: Maximum latency (seconds).
    """

    n: int
    p50: float
    p95: float
    p99: float
    mean: float
    max: float

    def as_dict(self) -> dict[str, float | int]:
        """Return the summary as a plain JSON-serialisable dict.

        Returns:
            Mapping with keys ``n``, ``p50``, ``p95``, ``p99``, ``mean``,
            ``max``.
        """
        return {
            "n": self.n,
            "p50": self.p50,
            "p95": self.p95,
            "p99": self.p99,
            "mean": self.mean,
            "max": self.max,
        }


def summarise_latency(samples: Sequence[float]) -> LatencySummary:
    """Summarise a latency sample into p50/p95/p99/mean/max.

    Args:
        samples: Sequence of durations in seconds. May be empty.

    Returns:
        A :class:`LatencySummary`. Empty input yields all zeros.
    """
    if not samples:
        return LatencySummary(n=0, p50=0.0, p95=0.0, p99=0.0, mean=0.0, max=0.0)
    arr = [float(s) for s in samples]
    total: float = sum(arr)
    return LatencySummary(
        n=len(arr),
        p50=percentile(arr, 50.0),
        p95=percentile(arr, 95.0),
        p99=percentile(arr, 99.0),
        mean=total / len(arr),
        max=max(arr),
    )


# --------------------------------------------------------------------------- #
# Time formatting
# --------------------------------------------------------------------------- #
_UNITS: Final[tuple[tuple[float, str], ...]] = (
    (3600.0, "h"),
    (60.0, "m"),
    (1.0, "s"),
    (1.0e-3, "ms"),
    (1.0e-6, "µs"),
)


def humanize(seconds: float) -> str:
    """Format ``seconds`` as a compact human-readable string.

    Args:
        seconds: Duration in seconds (may be non-negative float).

    Returns:
        A short string such as ``"1.24s"``, ``"312.0ms"``, or ``"2.5m"``.

    Raises:
        ValueError: If ``seconds`` is negative.
    """
    if seconds < 0:
        raise ValueError(f"seconds must be non-negative; got {seconds}")
    for factor, suffix in _UNITS:
        if seconds >= factor or suffix == "µs":
            value = seconds / factor
            if suffix == "s" and value >= 10.0:
                return f"{value:.1f}s"
            return f"{value:.2f}{suffix}"
    return f"{seconds:.2f}s"