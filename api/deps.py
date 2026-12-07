# FILE: api/deps.py
"""FastAPI dependency providers and application state.

Every route obtains its dependencies from this module so the underlying
implementations can be swapped by tests without touching route code.

The module owns the singleton :class:`AppState` that is populated during
application startup:

* ``feature_list`` — active feature-set version and names.
* ``nlp`` — loaded FlowLang model (serialiser + vectoriser + classifier).
* ``deep`` — loaded CNN-LSTM + autoencoder.
* ``ann`` — the active ANN backend + model (chosen by the registry pointer).
* ``rules`` — the default rule set.
* ``anomaly_scorer`` — the anomaly layer (autoencoder when available,
  otherwise a :class:`NullScorer`).
* ``starts_at`` — process start time (for ``uptime_seconds``).
* ``warm`` — whether all models are loaded successfully.

If any model is missing, :func:`get_state` returns a *degraded* state
where missing components are ``None`` and each route falls back to the
best available layer. This keeps the API usable while pipelines are still
running in the background — the ``/health`` endpoint reports the exact
state.

Synopsis objective served: §4.12 API — DI wiring; §4.12 warmup state for
``/health``.

Side effects: on startup, reads the registry pointers and loads models
into memory.
"""

from __future__ import annotations

import datetime as _dt
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import Depends, HTTPException, status

from config.paths import PATHS
from src.hybrid.anomaly import AnomalyScorer, NullScorer
from src.hybrid.rules import RuleSet, default_or_load
from src.registry.model_store import ModelStore
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("api.deps")


# --------------------------------------------------------------------------- #
# State container
# --------------------------------------------------------------------------- #
@dataclass
class AppState:
    """All runtime state the API needs.

    Attributes:
        feature_version: Active feature-set version.
        feature_list: Ordered feature names.
        nlp: Loaded FlowLang model bundle (``src.nlp.train.LoadedFlowLangModel``).
        deep: Loaded deep models bundle (``src.deep.train.LoadedDeepModels``).
        ann_backend: Active ANN backend name (``"sklearn"`` / ``"keras"``).
        ann: Loaded ANN bundle (``src.ann.train.LoadedANN``).
        rules: Default rule set.
        anomaly_scorer: Anomaly layer.
        store: Registry store.
        starts_at: Monotonic timestamp of process start.
        errors: List of errors that occurred during warmup.
    """

    feature_version: str = ""
    feature_list: list[str] = field(default_factory=list)
    nlp: Any = None
    deep: Any = None
    ann_backend: str = ""
    ann: Any = None
    rules: RuleSet = field(default_factory=default_or_load)
    anomaly_scorer: AnomalyScorer = field(default_factory=NullScorer)
    store: ModelStore = field(default_factory=ModelStore)
    starts_at: float = field(default_factory=time.monotonic)
    errors: list[str] = field(default_factory=list)

    @property
    def warm(self) -> bool:
        """Return ``True`` if every required model is loaded.

        Returns:
            Boolean flag.
        """
        return (
            self.nlp is not None
            and self.deep is not None
            and self.ann is not None
            and bool(self.feature_list)
        )

    def uptime_seconds(self) -> float:
        """Return process uptime in seconds.

        Returns:
            Monotonic seconds since :attr:`starts_at`.
        """
        return max(0.0, time.monotonic() - self.starts_at)

    def loaded_models(self) -> dict[str, str]:
        """Return ``model_name -> active_version`` for the loaded models.

        Returns:
            Dict of version strings.
        """
        out: dict[str, str] = {}
        for family, name in (
            ("nlp", "flowlang_linear"),
            ("deep", "cnn_lstm"),
            ("deep", "autoencoder"),
        ):
            version = self.store.active_version(family, name)
            if version:
                out[f"{family}/{name}"] = version
        if self.ann_backend:
            version = self.store.active_version("ann", self.ann_backend)
            if version:
                out[f"ann/{self.ann_backend}"] = version
        return out

    def summary(self) -> dict[str, Any]:
        """Return a JSON-serialisable summary of the state.

        Returns:
            Dict with warmup status, feature info and loaded models.
        """
        return {
            "warm": self.warm,
            "feature_version": self.feature_version,
            "n_features": len(self.feature_list),
            "ann_backend": self.ann_backend,
            "loaded_models": self.loaded_models(),
            "uptime_seconds": self.uptime_seconds(),
            "errors": list(self.errors),
        }


# --------------------------------------------------------------------------- #
# Singleton state
# --------------------------------------------------------------------------- #
_STATE: AppState = AppState()


def get_state() -> AppState:
    """Return the singleton :class:`AppState`.

    Routes should depend on this function (or the convenience aliases
    below) so tests can override it with ``app.dependency_overrides``.

    Returns:
        The current state.
    """
    return _STATE


# --------------------------------------------------------------------------- #
# Warmup
# --------------------------------------------------------------------------- #
def warmup() -> AppState:
    """Populate the singleton state by loading every model artifact.

    The function is idempotent: calling it twice returns the already
    warmed state. Missing artifacts are recorded in
    :attr:`AppState.errors` and the corresponding components are left
    ``None``; the API still starts in a degraded state.

    Returns:
        The populated :class:`AppState`.

    Side effects:
        Reads model bundles from ``artifacts/``. Loads them into memory.
    """
    global _STATE
    if _STATE.warm:
        return _STATE
    state = AppState()
    state.starts_at = time.monotonic()

    # 1. Feature list.
    try:
        from src.features.registry import active_version, load_active_features

        version = active_version()
        if version is None:
            raise ModelError("no active feature-set version")
        state.feature_version = version
        state.feature_list = load_active_features()
        _LOG.info(
            "feature set loaded",
            extra={"version": version, "n_features": len(state.feature_list)},
        )
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"feature set: {exc}")
        _LOG.warning("feature set unavailable", extra={"error": str(exc)})

    # 2. NLP.
    try:
        from src.nlp.train import load_model as load_nlp

        state.nlp = load_nlp()
        _LOG.info("NLP model loaded")
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"nlp: {exc}")
        _LOG.warning("NLP model unavailable", extra={"error": str(exc)})

    # 3. Deep (CNN-LSTM + autoencoder).
    try:
        from src.deep.train import load_deep_models

        state.deep = load_deep_models()
        _LOG.info("deep models loaded")
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"deep: {exc}")
        _LOG.warning("deep models unavailable", extra={"error": str(exc)})

    # 4. ANN — pick the backend with the better active metric.
    try:
        from src.ann.train import load_ann

        chosen = _pick_ann_backend(state.store)
        if chosen:
            state.ann_backend = chosen
            state.ann = load_ann(chosen)
            _LOG.info("ANN loaded", extra={"backend": chosen})
        else:
            state.errors.append("ann: no active backend")
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"ann: {exc}")
        _LOG.warning("ANN unavailable", extra={"error": str(exc)})

    # 5. Rules.
    try:
        state.rules = default_or_load()
        _LOG.info("rules loaded", extra={"n_rules": len(state.rules.rules)})
    except Exception as exc:  # noqa: BLE001
        state.errors.append(f"rules: {exc}")
        _LOG.warning("rules unavailable", extra={"error": str(exc)})

    # 6. Anomaly scorer (from the AE if available).
    if state.deep is not None and getattr(state.deep, "autoencoder", None) is not None:
        try:
            from src.hybrid.anomaly import AutoencoderScorer

            state.anomaly_scorer = AutoencoderScorer(model=state.deep.autoencoder)
        except Exception as exc:  # noqa: BLE001
            state.errors.append(f"anomaly: {exc}")
            state.anomaly_scorer = NullScorer()
    else:
        state.anomaly_scorer = NullScorer()

    _STATE = state
    _LOG.info(
        "warmup complete",
        extra={
            "warm": state.warm,
            "errors": len(state.errors),
            "loaded": state.loaded_models(),
        },
    )
    return state


def _pick_ann_backend(store: ModelStore) -> str:
    """Return the ANN backend with the highest active macro-F1.

    Args:
        store: Registry store.

    Returns:
        ``"sklearn"`` or ``"keras"``. Empty string if neither is active.
    """
    best: tuple[float, str] = (-1.0, "")
    for backend in ("sklearn", "keras"):
        try:
            version = store.active_version("ann", backend)
        except Exception:  # noqa: BLE001
            continue
        if not version:
            continue
        try:
            meta = store.load_metadata("ann", backend, version)
        except Exception:  # noqa: BLE001
            continue
        score = float(meta.metrics.get("macro_f1", 0.0))
        if score > best[0]:
            best = (score, backend)
    return best[1]


def reset_state() -> None:
    """Reset the singleton state (used by tests).

    Side effects:
        Replaces :data:`_STATE` with a fresh empty instance.
    """
    global _STATE
    _STATE = AppState()


# --------------------------------------------------------------------------- #
# Dependency wrappers
# --------------------------------------------------------------------------- #
def require_warm(state: AppState = Depends(get_state)) -> AppState:
    """Dependency that raises 503 if the API is not warm.

    Args:
        state: The current state.

    Returns:
        The state, unchanged.

    Raises:
        HTTPException: 503 if the state is not warm.
    """
    if not state.warm:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": "service_unavailable",
                "message": "models are not warm yet",
                "errors": list(state.errors),
            },
        )
    return state


def require_nlp(state: AppState = Depends(get_state)) -> Any:
    """Dependency that returns the NLP model.

    Args:
        state: The current state.

    Returns:
        The NLP model bundle.

    Raises:
        HTTPException: 503 if the NLP model is not loaded.
    """
    if state.nlp is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "nlp_unavailable"},
        )
    return state.nlp


def require_ann(state: AppState = Depends(get_state)) -> Any:
    """Dependency that returns the active ANN model.

    Args:
        state: The current state.

    Returns:
        The ANN bundle.

    Raises:
        HTTPException: 503 if the ANN is not loaded.
    """
    if state.ann is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "ann_unavailable"},
        )
    return state.ann


def require_features(state: AppState = Depends(get_state)) -> list[str]:
    """Dependency that returns the active feature list.

    Args:
        state: The current state.

    Returns:
        Feature names.

    Raises:
        HTTPException: 503 if no feature list is loaded.
    """
    if not state.feature_list:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "feature_set_unavailable"},
        )
    return list(state.feature_list)


# --------------------------------------------------------------------------- #
# Utilities
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    """Return the current time as an ISO-8601 UTC string.

    Returns:
        Timestamp string.
    """
    return _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"