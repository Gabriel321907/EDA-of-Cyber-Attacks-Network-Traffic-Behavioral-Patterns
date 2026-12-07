# FILE: src/utils/logger.py
"""Structured logging for CybersecurityEDA.

Provides a single :func:`get_logger` factory returning a configured
:class:`logging.Logger`. Two handlers are attached:

* A human-readable console handler (``StreamHandler``) with a compact format.
* A rotating JSON-lines file handler writing to ``artifacts/logs/<name>.jsonl``.

The JSON stream is what downstream tooling (dashboard live log panel,
audit reports) consumes.

Synopsis objective served: operational hygiene, observability of every
pipeline stage.

Side effects: creates ``artifacts/logs/`` on first use (via
``config.paths.PATHS``) and opens/rotates log files.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any, Final

from config.paths import PATHS

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
_CONSOLE_FORMAT: Final[str] = "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s"
_CONSOLE_DATEFMT: Final[str] = "%H:%M:%S"
_JSON_FILE_MAX_BYTES: Final[int] = 20 * 1024 * 1024
_JSON_FILE_BACKUPS: Final[int] = 5
_CONFIGURED: dict[str, logging.Logger] = {}


# --------------------------------------------------------------------------- #
# JSON formatter
# --------------------------------------------------------------------------- #
class _JsonFormatter(logging.Formatter):
    """Format a :class:`logging.LogRecord` as a single JSON line.

    The emitted object always contains ``ts``, ``level``, ``logger``,
    ``msg``. If ``record.args`` is a dict and the message is a ``%``-format
    string, the merged args are emitted under ``fields``; any ``extra``
    attributes set by the caller are preserved.
    """

    _RESERVED: Final[frozenset[str]] = frozenset(
        {
            "name", "msg", "args", "levelname", "levelno", "pathname",
            "filename", "module", "exc_info", "exc_text", "stack_info",
            "lineno", "funcName", "created", "msecs", "relativeCreated",
            "thread", "threadName", "processName", "process", "message",
            "asctime",
        }
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created))
            + f".{int(record.msecs):03d}Z",
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in self._RESERVED and not k.startswith("_")
        }
        if extras:
            payload["fields"] = _safe_json(extras)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def _safe_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_safe_json(v) for v in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def get_logger(name: str, level: int | str = logging.INFO) -> logging.Logger:
    """Return a configured logger with console + rotating JSON handlers."""
    if name in _CONFIGURED:
        return _CONFIGURED[name]

    if isinstance(level, str):
        resolved = logging.getLevelName(level.upper())
        if not isinstance(resolved, int):
            resolved = logging.INFO
        level = resolved

    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    console = logging.StreamHandler(stream=sys.stderr)
    console.setLevel(level)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT, _CONSOLE_DATEFMT))
    logger.addHandler(console)

    PATHS.artifacts_logs.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace("/", "_").replace("\\", "_")
    json_path: Path = PATHS.artifacts_logs / f"{safe_name}.jsonl"
    file_handler = logging.handlers.RotatingFileHandler(
        filename=str(json_path),
        maxBytes=_JSON_FILE_MAX_BYTES,
        backupCount=_JSON_FILE_BACKUPS,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(_JsonFormatter())
    logger.addHandler(file_handler)

    _CONFIGURED[name] = logger
    return logger


def configure_root(level: int | str = logging.INFO) -> None:
    """Configure the root logger (used when libraries log via ``__name__``)."""
    if isinstance(level, str):
        resolved = logging.getLevelName(level.upper())
        if not isinstance(resolved, int):
            resolved = logging.INFO
        level = resolved
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level)
        return
    root.setLevel(level)
    console = logging.StreamHandler(stream=sys.stderr)
    console.setFormatter(logging.Formatter(_CONSOLE_FORMAT, _CONSOLE_DATEFMT))
    root.addHandler(console)