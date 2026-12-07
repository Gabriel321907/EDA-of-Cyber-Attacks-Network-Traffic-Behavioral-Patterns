# FILE: src/utils/hash.py
"""Hashing utilities for CybersecurityEDA.

Provides:

* :func:`sha256_file` — streaming content hash used for dataset provenance
  (``docs/DATASET.md`` manifest, registry metadata sidecars).
* :func:`sha256_bytes` — for small in-memory payloads (configs, rule sets).
* :func:`stable_row_hash` — deterministic per-row hash over a stable subset
  of features used by ``src/ingest/dedupe.py``. The hash is versioned so
  future changes to the feature subset do not silently collide with past
  runs.
* :func:`hash_dataframe_rows` — vectorised variant for whole DataFrames.

No randomness is involved. All results are deterministic across runs,
platforms and Python versions (we never use ``hash()``).

Synopsis objective served: provenance, dedupe (R9 reproducibility).

Side effects: reads files from disk (``sha256_file``); pure otherwise.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import HashError

_LOG = get_logger("utils.hash")

_DEFAULT_CHUNK: int = 1 << 20  # 1 MiB
_ROW_HASH_VERSION: str = "v1"


# --------------------------------------------------------------------------- #
# File / byte hashing
# --------------------------------------------------------------------------- #
def sha256_file(path: Path, chunk_size: int = _DEFAULT_CHUNK) -> str:
    """Stream-hash a file with SHA-256.

    Args:
        path: File to hash.
        chunk_size: Read size in bytes (default 1 MiB).

    Returns:
        Lowercase hex digest of the file content.

    Raises:
        HashError: If the file is missing or unreadable.
    """
    if not path.exists():
        raise HashError(f"file not found for hashing: {rel(path)}")
    h = hashlib.sha256()
    try:
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(chunk_size)
                if not chunk:
                    break
                h.update(chunk)
    except OSError as exc:
        raise HashError(f"failed hashing {rel(path)}: {exc}") from exc
    return h.hexdigest()


def sha256_bytes(payload: bytes) -> str:
    """Compute SHA-256 of a byte string.

    Args:
        payload: Bytes to hash.

    Returns:
        Lowercase hex digest.
    """
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str, encoding: str = "utf-8") -> str:
    """Compute SHA-256 of a string.

    Args:
        text: String payload.
        encoding: Encoding used before hashing.

    Returns:
        Lowercase hex digest.
    """
    return sha256_bytes(text.encode(encoding))


# --------------------------------------------------------------------------- #
# Row hashing
# --------------------------------------------------------------------------- #
def _normalise_value(value: object) -> str:
    """Render a single cell value as a stable canonical string.

    Numeric values are formatted with ``repr`` of the underlying float to
    avoid locale-dependent formatting; NaN and None both map to ``"<na>"``.

    Args:
        value: Cell value from a pandas Series.

    Returns:
        Canonical string.
    """
    if value is None:
        return "<na>"
    try:
        if isinstance(value, float) and np.isnan(value):
            return "<na>"
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.floating, float)):
        return f"{float(value):.10g}"
    if isinstance(value, (np.integer, int)):
        return str(int(value))
    if isinstance(value, (np.bool_, bool)):
        return "1" if bool(value) else "0"
    return str(value)


def stable_row_hash(row: Sequence[object] | pd.Series) -> str:
    """Deterministically hash a single row's values.

    The format is versioned (``_ROW_HASH_VERSION``) and salted with the
    column count so that two different feature subsets never collide by
    accident.

    Args:
        row: Iterable of cell values or a pandas Series.

    Returns:
        Lowercase hex digest, stable across runs and platforms.
    """
    parts: list[str] = [_ROW_HASH_VERSION, f"n={len(row)}"]
    for value in row:
        parts.append(_normalise_value(value))
    payload = "|".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def hash_dataframe_rows(df: pd.DataFrame,
                        columns: Iterable[str],
                        keep_index: bool = False) -> pd.DataFrame:
    """Compute stable row hashes for every row of ``df``.

    Args:
        df: Input DataFrame.
        columns: Feature subset used to build the hash (never Timestamp).
        keep_index: If ``True``, returned DataFrame preserves ``df.index``.

    Returns:
        DataFrame with one column ``row_hash`` (and index if ``keep_index``).

    Raises:
        HashError: If any requested column is missing.
    """
    cols = list(columns)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise HashError(f"columns missing for row hash: {missing}")
    if not cols:
        raise HashError("empty column list for row hash")
    hashes: list[str] = []
    for values in df[cols].itertuples(index=False, name=None):
        hashes.append(stable_row_hash(values))
    index = df.index if keep_index else None
    return pd.DataFrame({"row_hash": hashes}, index=index)


def summarise_hashes(hashes: Sequence[str], prefix_len: int = 8) -> dict[str, object]:
    """Summarise a collection of row hashes for logging/reporting.

    Args:
        hashes: Sequence of hex digests (equal length expected).
        prefix_len: Prefix length used to report a deterministic sample.

    Returns:
        Dict with ``n``, ``n_unique``, ``duplicate_rows``, and
        ``sample_prefixes`` (the first 5 unique prefixes). Suitable for
        embedding directly in a manifest or cleaning report.
    """
    unique = set(hashes)
    prefixes = sorted({h[:prefix_len] for h in hashes})[:5]
    return {
        "n": len(hashes),
        "n_unique": len(unique),
        "duplicate_rows": len(hashes) - len(unique),
        "sample_prefixes": prefixes,
    }


# --------------------------------------------------------------------------- #
# Composite hashing
# --------------------------------------------------------------------------- #
def combine_hashes(hashes: Iterable[str]) -> str:
    """Combine multiple hex digests into a single SHA-256.

    Args:
        hashes: Iterable of hex digests.

    Returns:
        Hex digest of the concatenated inputs in iteration order.
    """
    h = hashlib.sha256()
    for item in hashes:
        h.update(item.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def hash_git_state(repo_root: Path) -> dict[str, str | bool]:
    """Capture a lightweight snapshot of the repo's git state.

    Used by ``src/registry/model_store.py`` to embed provenance in the
    metadata sidecar. Reads ``.git/HEAD`` and ``.git/refs/heads/<branch>``
    directly (no dependency on the ``git`` CLI) so this works inside Docker.

    Args:
        repo_root: Repository root path.

    Returns:
        Dict with ``commit`` (or ``""``), ``branch`` (or ``""``), and
        ``dirty`` (always ``False`` unless we can inspect the index, which
        we cannot safely without git; recorded as ``False``). Missing git
        metadata returns empty strings — the caller logs a warning.
    """
    git_dir = repo_root / ".git"
    result: dict[str, str | bool] = {"commit": "", "branch": "", "dirty": False}
    if not git_dir.is_dir():
        _LOG.debug("no .git directory", extra={"repo_root": rel(repo_root)})
        return result
    head = git_dir / "HEAD"
    if not head.exists():
        return result
    try:
        content = head.read_text(encoding="utf-8").strip()
    except OSError as exc:
        _LOG.warning("failed reading .git/HEAD", extra={"error": str(exc)})
        return result

    if content.startswith("ref:"):
        ref = content.split(":", 1)[1].strip()
        result["branch"] = ref.rsplit("/", 1)[-1]
        ref_path = git_dir / ref
        if ref_path.exists():
            try:
                result["commit"] = ref_path.read_text(encoding="utf-8").strip()
            except OSError:
                pass
        else:
            packed = git_dir / "packed-refs"
            if packed.exists():
                try:
                    for line in packed.read_text(encoding="utf-8").splitlines():
                        if line.startswith("#") or not line.strip():
                            continue
                        sha, _, name = line.partition(" ")
                        if name.strip() == ref:
                            result["commit"] = sha.strip()
                            break
                except OSError:
                    pass
    else:
        result["commit"] = content
    return result