# FILE: src/ingest/dedupe.py
"""Stable-hash deduplication for CybersecurityEDA.

Removes duplicate rows within a sampled Parquet by hashing a *stable*
feature subset (never ``timestamp``). Keeps the first occurrence in the
provided order, so callers should sort by file + row offset (the loader
already preserves the CSV row order) before calling.

The hash is versioned (``v1``) inside :mod:`src.utils.hash`. If the subset
or hashing changes, ``_HASH_VERSION_TAG`` must be bumped so that
previously-written dedupe caches don't accidentally collide with future
runs.

Synopsis objective served: §4.1 dedupe — report counts, keep first.

Side effects: none unless :func:`dedupe_files` is called, which writes the
deduped Parquets back in place (atomically, via ``write_parquet``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import pandas as pd

from config.paths import PATHS, rel
from src.utils.hash import hash_dataframe_rows, summarise_hashes
from src.utils.io import load_config, read_parquet, write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import DedupeError

_LOG = get_logger("ingest.dedupe")

_HASH_VERSION_TAG: str = "v1"
_DEFAULT_HASH_FEATURES: tuple[str, ...] = (
    "dst_port",
    "protocol",
    "flow_duration",
    "tot_fwd_pkts",
    "tot_bwd_pkts",
)


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class DedupeReport:
    """Outcome of a deduplication pass over one file.

    Attributes:
        path: Repo-relative file path.
        rows_in: Row count before dedupe.
        rows_out: Row count after dedupe.
        duplicates_removed: ``rows_in - rows_out``.
        duplicate_ratio: ``duplicates_removed / rows_in``.
        hash_features: Feature subset used to build the row hash.
        hash_version: Hash version tag.
        elapsed_seconds: Wall-clock cost.
    """

    path: str
    rows_in: int
    rows_out: int
    duplicates_removed: int
    duplicate_ratio: float
    hash_features: list[str] = field(default_factory=list)
    hash_version: str = _HASH_VERSION_TAG
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the report.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Hash-feature resolution
# --------------------------------------------------------------------------- #
def _resolve_hash_features(df: pd.DataFrame) -> list[str]:
    """Pick a stable feature subset for row hashing.

    Args:
        df: The DataFrame to hash.

    Returns:
        A non-empty list of columns present in ``df``.

    Raises:
        DedupeError: If no usable column is found.
    """
    cfg = load_config()
    configured = cfg.get("ingest", {}).get("dedupe_hash_features", [])
    candidates: list[str] = []
    for name in configured:
        canon = (
            name.strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )
        if canon == "dst_port":
            candidates.append("dst_port")
        elif canon == "protocol":
            candidates.append("protocol")
        elif canon == "flow_duration":
            candidates.append("flow_duration")
        elif canon == "tot_fwd_pkts":
            candidates.append("tot_fwd_pkts")
        elif canon == "tot_bwd_pkts":
            candidates.append("tot_bwd_pkts")
        elif canon == "src_ip":
            candidates.append("src_ip")
        elif canon == "dst_ip":
            candidates.append("dst_ip")
    present = [c for c in candidates if c in df.columns]
    if present:
        return present
    fallback = [c for c in _DEFAULT_HASH_FEATURES if c in df.columns]
    if fallback:
        return fallback
    all_columns = [
        c for c in df.columns if c not in {"timestamp", "flow_id", "label", "family"}
    ]
    if all_columns:
        return all_columns
    raise DedupeError("no usable columns for dedupe hashing")


# --------------------------------------------------------------------------- #
# Core dedupe
# --------------------------------------------------------------------------- #
def dedupe_frame(df: pd.DataFrame,
                 hash_features: Iterable[str] | None = None,
                 report_only: bool = False) -> tuple[pd.DataFrame, DedupeReport]:
    """Deduplicate ``df`` by stable row hash, keeping the first occurrence.

    Args:
        df: Input DataFrame (any order; order is preserved for kept rows).
        hash_features: Optional override for the hash columns. When
            ``None``, uses :func:`_resolve_hash_features`.
        report_only: If ``True``, compute the report without returning a
            deduped frame (the returned frame is ``df`` unchanged).

    Returns:
        Tuple of ``(deduped_frame, report)``.

    Raises:
        DedupeError: If no usable hash feature exists or hashing fails.
    """
    if df.empty:
        report = DedupeReport(
            path="<memory>",
            rows_in=0,
            rows_out=0,
            duplicates_removed=0,
            duplicate_ratio=0.0,
            hash_features=list(hash_features or []),
        )
        return df, report

    features = list(hash_features) if hash_features is not None else _resolve_hash_features(df)
    try:
        hash_df = hash_dataframe_rows(df, features, keep_index=True)
    except Exception as exc:  # noqa: BLE001
        raise DedupeError(f"failed computing row hashes: {exc}") from exc

    hashes = hash_df["row_hash"].tolist()
    summary = summarise_hashes(hashes)
    if report_only:
        report = DedupeReport(
            path="<memory>",
            rows_in=int(len(df)),
            rows_out=int(len(df)) - int(summary["duplicate_rows"]),
            duplicates_removed=int(summary["duplicate_rows"]),
            duplicate_ratio=(
                float(summary["duplicate_rows"]) / max(1, int(len(df)))
            ),
            hash_features=features,
        )
        return df, report

    mask = ~hash_df["row_hash"].duplicated(keep="first")
    deduped = df.loc[mask].reset_index(drop=True)
    report = DedupeReport(
        path="<memory>",
        rows_in=int(len(df)),
        rows_out=int(len(deduped)),
        duplicates_removed=int(len(df) - len(deduped)),
        duplicate_ratio=float(len(df) - len(deduped)) / max(1, int(len(df))),
        hash_features=features,
    )
    _LOG.info(
        "dedupe complete",
        extra={
            "rows_in": report.rows_in,
            "rows_out": report.rows_out,
            "removed": report.duplicates_removed,
        },
    )
    return deduped, report


# --------------------------------------------------------------------------- #
# File-level entry
# --------------------------------------------------------------------------- #
def dedupe_file(path: Path,
                in_place: bool = True,
                backup: bool = False) -> DedupeReport:
    """Deduplicate a sampled Parquet.

    Args:
        path: Absolute path to a sampled Parquet.
        in_place: If ``True`` (default), overwrite ``path`` atomically.
        backup: If ``True``, copy the original next to it as ``.bak.parquet``
            before overwriting.

    Returns:
        A populated :class:`DedupeReport` with ``path`` set to
        ``rel(path)``.

    Raises:
        DedupeError: If the file is missing or deduplication fails.
    """
    if not path.exists():
        raise DedupeError(f"dedupe input not found: {rel(path)}")
    with Timer(f"dedupe:{path.name}") as t:
        df = read_parquet(path)
        if backup:
            backup_path = path.with_suffix(".bak.parquet")
            write_parquet(df, backup_path)
            _LOG.info("dedupe backup written", extra={"path": rel(backup_path)})
        deduped, report = dedupe_frame(df)
        report.path = rel(path)
        report.elapsed_seconds = float(t.elapsed or 0.0)
        if in_place:
            write_parquet(deduped, path)
    return report


def dedupe_files(paths: Iterable[Path],
                 in_place: bool = True) -> list[DedupeReport]:
    """Deduplicate a batch of sample Parquets.

    Args:
        paths: Absolute paths to sampled Parquets.
        in_place: Whether to overwrite each file.

    Returns:
        A list of :class:`DedupeReport`, one per input file (same order).
    """
    reports: list[DedupeReport] = []
    for path in paths:
        try:
            reports.append(dedupe_file(path, in_place=in_place))
        except DedupeError as exc:
            _LOG.error("dedupe failed", extra={"path": rel(path), "error": str(exc)})
            raise
    return reports


def list_sample_files(samples_dir: Path | None = None) -> list[Path]:
    """Return every Parquet in the samples directory, sorted.

    Args:
        samples_dir: Optional override; defaults to ``PATHS.data_samples``.

    Returns:
        Sorted list of ``.parquet`` files (may be empty if nothing was
        sampled — the caller should check the manifest).
    """
    directory = samples_dir or PATHS.data_samples
    if not directory.exists():
        return []
    return sorted(p for p in directory.glob("*.parquet") if p.is_file())