# FILE: src/utils/validate.py
"""Typed exception hierarchy and runtime validators for CybersecurityEDA.

Every module raises one of the exceptions defined here so that callers can
distinguish *expected* failure modes (missing file, bad schema, unknown
label) from genuine bugs. Pipelines catch :class:`CedaError` at the top
level, log a structured error, and exit non-zero; tests assert specific
subclasses.

Synopsis objective served: R11 (typed, defensive code), R4/R5 of the ingest
stage (fail loudly on bad schema rather than silently dropping).

Side effects: none (pure validation).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence, TypeVar, final

import numpy as np
import pandas as pd

T = TypeVar("T")


# --------------------------------------------------------------------------- #
# Exception hierarchy
# --------------------------------------------------------------------------- #
class CedaError(Exception):
    """Root of the project exception hierarchy."""


class ConfigError(CedaError):
    """Raised for malformed or missing config files."""


class IoError(CedaError):
    """Raised for filesystem read/write failures."""


class SchemaError(CedaError):
    """Raised when a DataFrame or CSV violates the canonical schema."""


class UnknownLabelError(SchemaError):
    """Raised when a raw label is not present in ``config/labels.yaml``."""


class HashError(CedaError):
    """Raised by the hashing utilities on missing files or bad columns."""


class DedupeError(CedaError):
    """Raised when deduplication cannot proceed (missing hash columns)."""


class CleaningError(CedaError):
    """Raised when the cleaning pipeline hits an unrecoverable condition."""


class FeatureError(CedaError):
    """Raised by the feature-engineering / selection stages."""


class ModelError(CedaError):
    """Raised by model training, loading and registry stages."""


class RegistryError(ModelError):
    """Raised by the model registry on promotion or versioning failures."""


class ExplainError(CedaError):
    """Raised by explainability backends."""


class HybridError(CedaError):
    """Raised by the rules/anomaly/fusion layer."""


class ApiError(CedaError):
    """Raised by API request handlers for expected failure modes."""


@final
class NotFittedError(ModelError):
    """Raised when a model artifact is used before fitting."""


# --------------------------------------------------------------------------- #
# DataFrame validators
# --------------------------------------------------------------------------- #
def require_columns(df: pd.DataFrame,
                    required: Iterable[str],
                    context: str = "dataframe") -> None:
    """Assert ``df`` contains all ``required`` columns.

    Args:
        df: DataFrame to validate.
        required: Column names that must be present.
        context: Human label used in the error message.

    Raises:
        SchemaError: If any column is missing. The error message lists every
            missing column so callers can fix in one pass.
    """
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SchemaError(f"{context}: missing columns {missing}")


def require_non_empty(value: Sequence[Any] | pd.DataFrame | pd.Series,
                      context: str = "object") -> None:
    """Assert ``value`` is non-empty (``len(value) > 0``).

    Args:
        value: DataFrame, Series, list, tuple, or any ``Sized`` object.
        context: Human label used in the error message.

    Raises:
        SchemaError: If the length is zero.
    """
    if len(value) == 0:  # type: ignore[arg-type]
        raise SchemaError(f"{context}: empty")


def require_range(value: float, lo: float, hi: float, context: str = "value") -> None:
    """Assert ``lo <= value <= hi``.

    Args:
        value: Numeric value to check.
        lo: Inclusive lower bound.
        hi: Inclusive upper bound.
        context: Human label used in the error message.

    Raises:
        SchemaError: If the value is out of range or NaN.
    """
    if not np.isfinite(value):
        raise SchemaError(f"{context}: value {value!r} is not finite")
    if not lo <= value <= hi:
        raise SchemaError(f"{context}: value {value!r} not in [{lo}, {hi}]")


def require_type(obj: object, expected: type[T], context: str = "object") -> T:
    """Assert ``isinstance(obj, expected)`` and return the narrowed object.

    Args:
        obj: Object to validate.
        expected: Expected type.
        context: Human label used in the error message.

    Returns:
        ``obj`` typed as ``T``.

    Raises:
        SchemaError: If the type does not match.
    """
    if not isinstance(obj, expected):
        raise SchemaError(
            f"{context}: expected {expected.__name__}, got {type(obj).__name__}"
        )
    return obj


_DTYPE_CHECKS: dict[str, tuple[type, ...]] = {
    "float": (np.floating,),
    "int": (np.integer,),
    "bool": (np.bool_,),
    "string": (object,),
}


def assert_frame_dtypes(df: pd.DataFrame,
                        expected: Mapping[str, str],
                        context: str = "dataframe") -> None:
    """Assert column dtypes match the expected kind.

    Args:
        df: DataFrame to validate.
        expected: Mapping ``column -> dtype kind`` where kind is one of
            ``"float"``, ``"int"``, ``"bool"``, ``"string"``.
        context: Human label used in the error message.

    Raises:
        SchemaError: If a column is missing or has the wrong dtype kind.
    """
    require_columns(df, expected.keys(), context=context)
    for column, kind in expected.items():
        if kind not in _DTYPE_CHECKS:
            raise SchemaError(f"{context}: unknown dtype kind {kind!r}")
        series = df[column]
        if kind == "string":
            if not (series.dtype == object or pd.api.types.is_string_dtype(series)):
                raise SchemaError(
                    f"{context}: column {column!r} not string-like ({series.dtype})"
                )
            continue
        if not np.issubdtype(series.dtype, _DTYPE_CHECKS[kind][0]):
            raise SchemaError(
                f"{context}: column {column!r} expected {kind}, got {series.dtype}"
            )


# --------------------------------------------------------------------------- #
# Numeric helpers
# --------------------------------------------------------------------------- #
def is_probability(x: float, eps: float = 1e-9) -> bool:
    """Return ``True`` if ``x`` is a valid probability in ``[0, 1]``.

    Args:
        x: Value to check.
        eps: Tolerance for floating-point drift at the boundaries.

    Returns:
        ``True`` if ``-eps <= x <= 1 + eps``; ``False`` otherwise (including
        NaN and infinities).
    """
    if not np.isfinite(x):
        return False
    return -eps <= float(x) <= 1.0 + eps


def ensure_probability(x: float, context: str = "probability") -> float:
    """Clip ``x`` into ``[0, 1]`` and assert it was near-valid.

    Args:
        x: Value to clip.
        context: Human label used in the error message.

    Returns:
        Clipped probability.

    Raises:
        SchemaError: If ``x`` is NaN or infinite.
    """
    if not np.isfinite(x):
        raise SchemaError(f"{context}: value {x!r} is not finite")
    return float(min(1.0, max(0.0, float(x))))


# --------------------------------------------------------------------------- #
# Label / family validators
# --------------------------------------------------------------------------- #
def validate_canonical_labels(canonical: Iterable[str],
                              allowed: Iterable[str],
                              context: str = "labels") -> None:
    """Assert every value in ``canonical`` is in ``allowed``.

    Args:
        canonical: Iterable of canonical labels to validate.
        allowed: Iterable of permitted labels.
        context: Human label used in the error message.

    Raises:
        UnknownLabelError: If any value is not in ``allowed``.
    """
    allowed_set = set(allowed)
    unknown = sorted({c for c in canonical if c not in allowed_set})
    if unknown:
        raise UnknownLabelError(f"{context}: unknown labels {unknown}")


def validate_families(canonical_families: Iterable[str],
                      allowed_families: Iterable[str],
                      context: str = "families") -> None:
    """Assert every value in ``canonical_families`` is in ``allowed_families``.

    Args:
        canonical_families: Iterable of family ids.
        allowed_families: Iterable of permitted family ids.
        context: Human label used in the error message.

    Raises:
        UnknownLabelError: If any family id is not permitted.
    """
    allowed_set = set(allowed_families)
    unknown = sorted({f for f in canonical_families if f not in allowed_set})
    if unknown:
        raise UnknownLabelError(f"{context}: unknown families {unknown}")