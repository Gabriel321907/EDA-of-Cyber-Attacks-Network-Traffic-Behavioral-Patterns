# FILE: src/utils/io.py
"""Typed I/O helpers for CybersecurityEDA.

Wraps the boilerplate of reading/writing Parquet, CSV, JSON and YAML with:

* Consistent encoding (``utf-8-sig`` on read, ``utf-8`` on write).
* Atomic writes (temp file then rename) so a crashed process never leaves a
  half-written artifact.
* Typed failure modes via :class:`src.utils.validate.IoError`.
* A single :func:`load_config` used by every pipeline stage to read
  ``config/*.yaml``.

Synopsis objective served: reproducibility, artifact integrity, R10 (all
paths resolved via ``config.paths``).

Side effects: creates parent directories of write targets; writes files.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

import pandas as pd
import yaml

from config.paths import PATHS, rel
from src.utils.logger import get_logger
from src.utils.validate import ConfigError
from src.utils.validate import IoError as ProjectIoError

_LOG = get_logger("utils.io")


# --------------------------------------------------------------------------- #
# Atomic write helper
# --------------------------------------------------------------------------- #
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Atomically write ``data`` to ``path``.

    Args:
        path: Destination file path. Parent directories are created.
        data: Bytes to write.

    Side effects:
        Creates parent directories, writes a temp file in the same directory,
        then ``os.replace``-s it to ``path``.

    Raises:
        ProjectIoError: If the write fails for any reason.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(path.parent))
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError as exc:
        raise ProjectIoError(f"failed atomic write to {rel(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Parquet
# --------------------------------------------------------------------------- #
def read_parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    """Read a Parquet file into a DataFrame.

    Args:
        path: Absolute path to a ``.parquet`` file.
        columns: Optional subset of columns to load.

    Returns:
        Loaded DataFrame.

    Raises:
        ProjectIoError: If the file is missing or unreadable.
    """
    if not path.exists():
        raise ProjectIoError(f"parquet not found: {rel(path)}")
    try:
        return pd.read_parquet(path, columns=columns)
    except Exception as exc:
        raise ProjectIoError(f"failed reading parquet {rel(path)}: {exc}") from exc


def write_parquet(df: pd.DataFrame, path: Path, compression: str = "snappy") -> None:
    """Atomically write ``df`` to ``path`` as Parquet.

    Args:
        df: DataFrame to persist.
        path: Destination file path.
        compression: Parquet compression codec (default ``"snappy"``).

    Raises:
        ProjectIoError: If the write fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".parquet", dir=str(path.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        df.to_parquet(tmp_path, compression=compression, index=False)
        os.replace(tmp_path, path)
        _LOG.info("wrote parquet", extra={"path": rel(path), "rows": int(len(df))})
    except Exception as exc:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise ProjectIoError(f"failed writing parquet {rel(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# CSV
# --------------------------------------------------------------------------- #
def read_csv(path: Path,
             encoding: str = "utf-8-sig",
             dtype: Mapping[str, str] | None = None,
             **kwargs: Any) -> pd.DataFrame:
    """Read a CSV, defaulting to BOM-stripping encoding.

    Args:
        path: Absolute path to a CSV.
        encoding: File encoding; ``utf-8-sig`` strips the BOM.
        dtype: Optional per-column dtype overrides.
        **kwargs: Forwarded to :func:`pandas.read_csv`.

    Returns:
        Loaded DataFrame.

    Raises:
        ProjectIoError: If the file is missing or unreadable.
    """
    if not path.exists():
        raise ProjectIoError(f"csv not found: {rel(path)}")
    try:
        return pd.read_csv(path, encoding=encoding, dtype=dtype, **kwargs)
    except Exception as exc:
        raise ProjectIoError(f"failed reading csv {rel(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def read_json(path: Path) -> Any:
    """Read a JSON file.

    Args:
        path: Absolute path to a JSON file.

    Returns:
        Parsed Python object.

    Raises:
        ProjectIoError: If the file is missing or invalid.
    """
    if not path.exists():
        raise ProjectIoError(f"json not found: {rel(path)}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        raise ProjectIoError(f"failed reading json {rel(path)}: {exc}") from exc


def write_json(obj: Any, path: Path, indent: int = 2, sort_keys: bool = False) -> None:
    """Atomically write ``obj`` as UTF-8 JSON.

    Args:
        obj: JSON-serialisable object.
        path: Destination file path.
        indent: Indentation for pretty-printing.
        sort_keys: Whether to sort keys (deterministic diffs).
    """
    try:
        payload = json.dumps(obj, indent=indent, sort_keys=sort_keys,
                             ensure_ascii=False, default=str)
    except (TypeError, ValueError) as exc:
        raise ProjectIoError(f"failed to serialise json for {rel(path)}: {exc}") from exc
    _atomic_write_bytes(path, payload.encode("utf-8"))
    _LOG.debug("wrote json", extra={"path": rel(path)})


# --------------------------------------------------------------------------- #
# YAML
# --------------------------------------------------------------------------- #
def read_yaml(path: Path) -> Any:
    """Read a YAML file.

    Args:
        path: Absolute path to a ``.yaml``/``.yml`` file.

    Returns:
        Parsed Python object.

    Raises:
        ProjectIoError: If the file is missing or malformed.
    """
    if not path.exists():
        raise ProjectIoError(f"yaml not found: {rel(path)}")
    try:
        with path.open("r", encoding="utf-8") as fh:
            return yaml.safe_load(fh)
    except (OSError, yaml.YAMLError) as exc:
        raise ProjectIoError(f"failed reading yaml {rel(path)}: {exc}") from exc


def write_yaml(obj: Any, path: Path) -> None:
    """Atomically write ``obj`` as UTF-8 YAML.

    Args:
        obj: YAML-serialisable object.
        path: Destination file path.
    """
    try:
        text = yaml.safe_dump(obj, sort_keys=False, allow_unicode=True)
    except yaml.YAMLError as exc:
        raise ProjectIoError(f"failed to serialise yaml for {rel(path)}: {exc}") from exc
    _atomic_write_bytes(path, text.encode("utf-8"))
    _LOG.debug("wrote yaml", extra={"path": rel(path)})


# --------------------------------------------------------------------------- #
# Text
# --------------------------------------------------------------------------- #
def read_text(path: Path, encoding: str = "utf-8") -> str:
    """Read a text file.

    Args:
        path: Absolute path.
        encoding: File encoding (default ``utf-8``).

    Returns:
        File contents as a string.

    Raises:
        ProjectIoError: If the file cannot be read.
    """
    if not path.exists():
        raise ProjectIoError(f"text not found: {rel(path)}")
    try:
        return path.read_text(encoding=encoding)
    except OSError as exc:
        raise ProjectIoError(f"failed reading text {rel(path)}: {exc}") from exc


def write_text(text: str, path: Path, encoding: str = "utf-8") -> None:
    """Atomically write ``text`` to ``path``.

    Args:
        text: String content.
        path: Destination file path.
        encoding: File encoding (default ``utf-8``).
    """
    _atomic_write_bytes(path, text.encode(encoding))
    _LOG.debug("wrote text", extra={"path": rel(path), "bytes": len(text)})


# --------------------------------------------------------------------------- #
# Directory helpers
# --------------------------------------------------------------------------- #
def list_files(directory: Path, pattern: str = "*") -> list[Path]:
    """List files matching ``pattern`` under ``directory`` (non-recursive).

    Args:
        directory: Directory to scan.
        pattern: Glob pattern (default ``"*"``).

    Returns:
        Sorted list of matching paths. Empty if ``directory`` does not exist.
    """
    if not directory.exists():
        return []
    return sorted(p for p in directory.glob(pattern) if p.is_file())


def iter_lines(path: Path, encoding: str = "utf-8") -> Iterator[str]:
    """Yield lines of a text file, stripping trailing newlines.

    Args:
        path: Absolute path.
        encoding: File encoding.

    Yields:
        Each line without trailing ``\\n`` or ``\\r\\n``.

    Raises:
        ProjectIoError: If the file cannot be opened.
    """
    if not path.exists():
        raise ProjectIoError(f"text not found: {rel(path)}")
    try:
        with path.open("r", encoding=encoding) as fh:
            for line in fh:
                yield line.rstrip("\r\n")
    except OSError as exc:
        raise ProjectIoError(f"failed iterating {rel(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Config loaders
# --------------------------------------------------------------------------- #
_CONFIG_CACHE: dict[str, Any] = {}


def load_config(path: Path | None = None, use_cache: bool = True) -> dict[str, Any]:
    """Load and cache ``config/config.yaml``.

    Args:
        path: Optional override; defaults to ``PATHS.config_yaml``.
        use_cache: If ``True`` (default) returns a cached copy.

    Returns:
        Parsed config mapping.

    Raises:
        ConfigError: If the file is missing or the top level is not a dict.
    """
    p = path or PATHS.config_yaml
    key = str(p.resolve())
    if use_cache and key in _CONFIG_CACHE:
        return _CONFIG_CACHE[key]
    data = read_yaml(p)
    if not isinstance(data, dict):
        raise ConfigError(f"config root must be a mapping: {rel(p)}")
    _CONFIG_CACHE[key] = data
    return data


def load_labels() -> dict[str, Any]:
    """Load and cache ``config/labels.yaml``.

    Returns:
        Parsed labels mapping.

    Raises:
        ConfigError: If the file is malformed.
    """
    return _load_cached_yaml(PATHS.labels_yaml)


def load_models_config() -> dict[str, Any]:
    """Load and cache ``config/models.yaml``.

    Returns:
        Parsed models config mapping.
    """
    return _load_cached_yaml(PATHS.models_yaml)


def _load_cached_yaml(path: Path) -> dict[str, Any]:
    """Internal cached YAML loader shared by labels/models configs.

    Args:
        path: Absolute path.

    Returns:
        Parsed mapping.

    Raises:
        ConfigError: If the root is not a mapping.
    """
    key = str(path.resolve())
    if key in _CONFIG_CACHE:
        return _CONFIG_CACHE[key]
    data = read_yaml(path)
    if not isinstance(data, dict):
        raise ConfigError(f"yaml root must be a mapping: {rel(path)}")
    _CONFIG_CACHE[key] = data
    return data


def clear_config_cache() -> None:
    """Clear the in-process YAML cache (used by tests).

    Side effects:
        Empties :data:`_CONFIG_CACHE`.
    """
    _CONFIG_CACHE.clear()


# --------------------------------------------------------------------------- #
# Export helper: iterable -> DataFrame
# --------------------------------------------------------------------------- #
def iter_to_frame(rows: Iterable[Mapping[str, Any]]) -> pd.DataFrame:
    """Materialise an iterable of mappings into a DataFrame.

    Args:
        rows: Iterable of mapping objects (same keys per row).

    Returns:
        A DataFrame. Empty input yields an empty DataFrame.
    """
    materialised = list(rows)
    return pd.DataFrame(materialised)