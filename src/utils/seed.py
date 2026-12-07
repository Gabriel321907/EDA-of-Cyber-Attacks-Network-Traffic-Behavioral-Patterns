# FILE: src/utils/seed.py
"""Global random seed management for CybersecurityEDA.

Every pipeline stage must call :func:`set_global_seed` exactly once before
touching any random generator (Python ``random``, NumPy, scikit-learn,
TensorFlow, PyTorch). This module is the single source of truth for seeding.

Synopsis objective served: R9 — reproducibility is graded, all randomness
must be seeded from config.

Side effects: mutates global RNG state in the standard libraries listed
above. Enables deterministic TensorFlow ops and disables cuDNN autotuning
when TF is installed.
"""

from __future__ import annotations

import os
import random
from typing import Final

from src.utils.logger import get_logger

_LOG = get_logger("utils.seed")

_DEFAULT_SEED: Final[int] = 1337
_APPLIED_SEED: int | None = None


def set_global_seed(seed: int | None = None) -> int:
    """Seed every RNG used by the project.

    Args:
        seed: Integer seed. ``None`` falls back to ``1337`` (project default
            matching ``config/config.yaml:seed.random_state``).

    Returns:
        The seed actually applied, so callers can log or persist it.

    Side effects:
        * Sets ``PYTHONHASHSEED`` (for processes spawned after this call).
        * Seeds ``random``, ``numpy.random``.
        * Seeds ``random_state`` for scikit-learn via NumPy global.
        * If TensorFlow is importable: sets ``TF_DETERMINISTIC_OPS=1``,
          ``TF_CUDNN_DETERMINISTIC=1``, and calls ``tf.random.set_seed``.
        * If PyTorch is importable: sets ``torch.manual_seed`` and
          ``torch.cuda.manual_seed_all``.

    Note:
        Idempotent for a given ``seed``; repeated calls with the same value
        are cheap no-ops on the expensive (TF/PyTorch) branches.
    """
    global _APPLIED_SEED
    if seed is None:
        seed = _DEFAULT_SEED

    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # pragma: no cover - NumPy is a hard dep
        _LOG.warning("NumPy unavailable; only Python random seeded")

    if _APPLIED_SEED != seed:
        os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
        os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")
        os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        try:
            import tensorflow as tf  # type: ignore[import-not-found]

            tf.random.set_seed(seed)
            try:
                tf.config.experimental.enable_op_determinism()
            except (AttributeError, RuntimeError):
                pass
            _LOG.debug("TensorFlow seeded", extra={"seed": seed})
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover - defensive
            _LOG.warning("TensorFlow seeding failed", extra={"error": str(exc)})

        try:
            import torch  # type: ignore[import-not-found]

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            _LOG.debug("PyTorch seeded", extra={"seed": seed})
        except ImportError:
            pass
        except Exception as exc:  # pragma: no cover
            _LOG.warning("PyTorch seeding failed", extra={"error": str(exc)})

    _APPLIED_SEED = seed
    _LOG.info("Global seed applied", extra={"seed": seed})
    return seed


def current_seed() -> int | None:
    """Return the seed last applied, or ``None`` if none has been set.

    Returns:
        The integer seed most recently applied via :func:`set_global_seed`.
    """
    return _APPLIED_SEED


def seed_from_config(config: dict) -> int:
    """Convenience wrapper that reads the seed from a loaded config dict.

    Args:
        config: Parsed ``config/config.yaml`` mapping.

    Returns:
        The applied seed.
    """
    seed_block = config.get("seed", {}) if isinstance(config, dict) else {}
    seed = int(seed_block.get("random_state", _DEFAULT_SEED))
    return set_global_seed(seed)