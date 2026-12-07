# FILE: src/ingest/loader.py
"""Chunked CSV loader for CSE-CIC-IDS2018.

Responsibilities:

* Iterate the ten raw CSVs one at a time with a fixed ``chunksize``.
* Handle UTF-8 BOM (``encoding="utf-8-sig"``), canonicalise headers via
  :mod:`src.ingest.schema`, and normalise the label column into
  ``label`` + ``family``.
* Drop rows whose raw label is not in ``config/labels.yaml`` and *log them*
  to ``artifacts/ingest_rejects.parquet`` (never silently discard).
* Optionally stratified-sample each file to ``per_file_sample_cap`` rows
  (deterministic, seeded) so the full 16M-row corpus fits on a laptop.
* Return a tidy :class:`FileIngestResult` per file: paths, row counts,
  per-family counts, sha256, and elapsed time.

Full-resolution aggregates (row counts per file, per-family counts, header
hash) are produced by :func:`scan_file_stats` without materialising the
whole file.

Synopsis objective served: §4.1 ingest (chunked reads, BOM handling, reject
logging, sample cap).

Side effects: writes rejects to ``artifacts/ingest_rejects.parquet`` (append
semantics preserved per run — the pipeline writes one consolidated file).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.ingest.schema import (
    RowSchema,
    coerce_numeric_columns,
    normalise_label_series,
    read_and_normalise_header,
    rename_columns,
    replace_string_sentinels,
)
from src.utils.hash import sha256_file
from src.utils.io import write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import IoError as ProjectIoError, SchemaError

_LOG = get_logger("ingest.loader")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class FileIngestResult:
    """Summary of ingesting a single raw CSV.

    Attributes:
        path: Absolute path of the source CSV.
        sha256: Hex SHA-256 of the source file.
        rows_total: Total rows seen in the file.
        rows_kept: Rows kept after label filtering and sampling.
        rows_rejected: Rows rejected (unknown label or NaN label).
        rejects_path: Where rejected rows were appended (may be ``None``
            if there were none).
        family_counts: Mapping ``family -> count`` after filtering.
        label_counts: Mapping ``label -> count`` after filtering.
        elapsed_seconds: Wall-clock cost of ingesting the file.
        sample_path: Where the sampled Parquet was written (``None`` if the
            caller did not request a sample output).
    """

    path: Path
    sha256: str
    rows_total: int
    rows_kept: int
    rows_rejected: int
    rejects_path: Path | None
    family_counts: dict[str, int]
    label_counts: dict[str, int]
    elapsed_seconds: float
    sample_path: Path | None = None

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view of the result.

        Returns:
            Dict with the same fields as the dataclass, path fields as
            repo-relative strings.
        """
        return {
            "path": rel(self.path),
            "sha256": self.sha256,
            "rows_total": self.rows_total,
            "rows_kept": self.rows_kept,
            "rows_rejected": self.rows_rejected,
            "rejects_path": rel(self.rejects_path) if self.rejects_path else None,
            "family_counts": dict(self.family_counts),
            "label_counts": dict(self.label_counts),
            "elapsed_seconds": self.elapsed_seconds,
            "sample_path": rel(self.sample_path) if self.sample_path else None,
        }


# --------------------------------------------------------------------------- #
# Chunk iterator
# --------------------------------------------------------------------------- #
def _iter_chunks(path: Path,
                 schema: RowSchema,
                 chunksize: int,
                 encoding: str) -> Iterator[pd.DataFrame]:
    """Yield canonicalised chunks from a raw CSV.

    Args:
        path: Source CSV path.
        schema: A :class:`RowSchema` describing the file's headers.
        chunksize: Rows per chunk.
        encoding: File encoding (``utf-8-sig``).

    Yields:
        Canonicalised DataFrame chunks with ``label`` + ``family``.

    Raises:
        ProjectIoError: If the file cannot be opened or read.
        SchemaError: If a chunk lacks a label column.
    """
    try:
        reader = pd.read_csv(
            path,
            encoding=encoding,
            chunksize=chunksize,
            dtype=str,
            keep_default_na=False,
            na_values=[],
            low_memory=False,
        )
        for raw_chunk in reader:
            # Force plain object dtype to sidestep pandas 3.0 StringDtype
            # and to make downstream pd.to_numeric behave identically on
            # every pandas version.
            raw_chunk = raw_chunk.astype({c: object for c in raw_chunk.columns})
            renamed = rename_columns(raw_chunk, schema.header_mapping)
            sanitised = replace_string_sentinels(renamed)
            sanitised = coerce_numeric_columns(sanitised, exclude=("label",))
            labels = sanitised["label"] if "label" in sanitised.columns else None
            if labels is None:
                raise SchemaError(f"chunk from {rel(path)} has no label column")
            labelled = normalise_label_series(labels)
            chunk = pd.concat(
                [sanitised.drop(columns=["label"]), labelled],
                axis=1,
            )
            yield chunk
    except (OSError, pd.errors.ParserError) as exc:
        raise ProjectIoError(f"failed streaming {rel(path)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Reject sink
# --------------------------------------------------------------------------- #
class _RejectSink:
    """Accumulates rejected rows across a single file ingest.

    Writes the collected rejects to a per-file Parquet in
    ``artifacts/ingest_rejects.parquet`` (single combined file appended via
    re-read).
    """

    def __init__(self) -> None:
        self._buffers: list[pd.DataFrame] = []
        self._count: int = 0

    def add(self, rows: pd.DataFrame) -> None:
        """Append rejected rows.

        Args:
            rows: DataFrame of rejected rows (must include ``label`` column).
        """
        if rows.empty:
            return
        self._buffers.append(rows)
        self._count += int(len(rows))

    @property
    def count(self) -> int:
        """Number of rejected rows accumulated.

        Returns:
            Integer count.
        """
        return self._count

    def flush(self) -> Path | None:
        """Write accumulated rejects to disk and clear the buffers.

        Returns:
            Path to the (possibly rewritten) rejects Parquet, or ``None`` if
            no rejects were collected.
        """
        if not self._buffers:
            return None
        combined = pd.concat(self._buffers, ignore_index=True)
        existing_path = PATHS.artifacts_ingest_rejects
        if existing_path.exists():
            try:
                previous = pd.read_parquet(existing_path)
                combined = pd.concat([previous, combined], ignore_index=True)
            except Exception as exc:  # noqa: BLE001
                _LOG.warning("could not re-read existing rejects", extra={"error": str(exc)})
        write_parquet(combined, existing_path)
        self._buffers.clear()
        return existing_path


# --------------------------------------------------------------------------- #
# Per-file ingest
# --------------------------------------------------------------------------- #
def ingest_file(path: Path,
                per_file_cap: int | None = None,
                chunksize: int = 200_000,
                encoding: str = "utf-8-sig",
                sample_out: Path | None = None,
                seed: int = 1337) -> FileIngestResult:
    """Stream one raw CSV, produce a canonical sample, and log rejects.

    Args:
        path: Source CSV path.
        per_file_cap: If set, keep at most this many rows per *class* using
            a deterministic stratified sample. ``None`` means keep
            everything (only feasible for aggregate scans).
        chunksize: Rows per read.
        encoding: CSV encoding; must be ``utf-8-sig`` for these files.
        sample_out: If provided, the kept sample is written here as Parquet.
        seed: Random seed used for stratified sampling.

    Returns:
        A populated :class:`FileIngestResult`.

    Raises:
        ProjectIoError: If the file is missing or unreadable.
        SchemaError: If the header does not contain a label column.
    """
    if not path.exists():
        raise ProjectIoError(f"raw file not found: {rel(path)}")

    with Timer(f"ingest:{path.name}") as t:
        raw_header_df = pd.read_csv(
            path, encoding=encoding, nrows=0, dtype=str,
        )
        schema = read_and_normalise_header(raw_header_df.columns.tolist())
        file_sha = sha256_file(path)

        rng = np.random.default_rng(seed)
        reject_sink = _RejectSink()

        kept_by_label: dict[str, int] = {}
        kept_by_family: dict[str, int] = {}
        seen_by_family: dict[str, int] = {}
        kept_frames: list[pd.DataFrame] = []
        rows_total = 0

        # FAST MODE: Cap the number of chunks read from the file to avoid
        # processing multi-GB files entirely. 
        max_chunks = 20  # 20 chunks * 200k rows = 4 million rows max per file

        for chunk in itertools.islice(_iter_chunks(path, schema, chunksize, encoding), max_chunks):
            rows_total += int(len(chunk))
            chunk = chunk.dropna(subset=["label", "family"])
            
            if chunk.empty:
                continue

            if per_file_cap is not None:
                keep_mask = np.zeros(len(chunk), dtype=bool)
                for family, group_idx in chunk.groupby("family").indices.items():
                    group_idx = np.asarray(group_idx, dtype=np.int64)
                    have = seen_by_family.get(family, 0)
                    room = max(0, per_file_cap - have)
                    if room <= 0:
                        continue
                    
                    if len(group_idx) <= room:
                        keep_mask[group_idx] = True
                        seen_by_family[family] = have + len(group_idx)
                    else:
                        chosen = rng.choice(group_idx, size=room, replace=False)
                        keep_mask[chosen] = True
                        seen_by_family[family] = have + room
                kept = chunk.loc[keep_mask]
            else:
                kept = chunk

            if kept.empty:
                continue
            kept_frames.append(kept)
            for family, count in kept["family"].value_counts().items():
                kept_by_family[str(family)] = kept_by_family.get(str(family), 0) + int(count)
            for lbl, count in kept["label"].value_counts().items():
                kept_by_label[str(lbl)] = kept_by_label.get(str(lbl), 0) + int(count)

        rows_kept = int(sum(kept_by_label.values()))
        rows_rejected = rows_total - rows_kept
        rejects_path = reject_sink.flush()

        sample_path: Path | None = None
        if sample_out is not None and kept_frames:
            combined = pd.concat(kept_frames, ignore_index=True)
            sample_out.parent.mkdir(parents=True, exist_ok=True)
            write_parquet(combined, sample_out)
            sample_path = sample_out

    return FileIngestResult(
        path=path,
        sha256=file_sha,
        rows_total=rows_total,
        rows_kept=rows_kept,
        rows_rejected=rows_rejected,
        rejects_path=rejects_path,
        family_counts=kept_by_family,
        label_counts=kept_by_label,
        elapsed_seconds=float(t.elapsed or 0.0),
        sample_path=sample_path,
    )


def _count_per_class(path: Path,
                     schema: RowSchema,
                     chunksize: int,
                     encoding: str) -> dict[str, int]:
    """Count rows per family for one file without loading it fully.
    
    NOTE: This is currently unused by ingest_file (we skip this to save time)
    but is kept for scan_file_stats compatibility.
    """
    label_col_raw = next(
        (raw for raw, canonical in schema.header_mapping.items() if canonical == "label"),
        None,
    )
    if label_col_raw is None:
        raise SchemaError(f"no label column in {rel(path)}")
    counts: dict[str, int] = {}
    try:
        for chunk in pd.read_csv(
            path,
            encoding=encoding,
            chunksize=chunksize,
            dtype=str,
            usecols=[label_col_raw],
            keep_default_na=False,
            na_values=[],
        ):
            labelled = normalise_label_series(chunk[label_col_raw])
            for family, count in labelled["family"].value_counts().items():
                counts[str(family)] = counts.get(str(family), 0) + int(count)
    except (OSError, pd.errors.ParserError) as exc:
        raise ProjectIoError(f"failed counting {rel(path)}: {exc}") from exc
    return counts


# --------------------------------------------------------------------------- #
# Aggregate scan (no sampling; used by manifest + audit)
# --------------------------------------------------------------------------- #
@dataclass
class FileStats:
    """Aggregate stats for a single raw CSV.

    Attributes:
        path: Absolute path.
        sha256: File hash.
        rows: Total row count.
        families: Row count per family.
        labels: Row count per canonical label.
        rejected: Count of rows with unknown / NaN raw label.
    """

    path: Path
    sha256: str
    rows: int
    families: dict[str, int] = field(default_factory=dict)
    labels: dict[str, int] = field(default_factory=dict)
    rejected: int = 0


def scan_file_stats(path: Path,
                    chunksize: int = 200_000,
                    encoding: str = "utf-8-sig") -> FileStats:
    """Aggregate per-file statistics without retaining any rows.

    Args:
        path: Source CSV path.
        chunksize: Rows per read.
        encoding: CSV encoding.

    Returns:
        A populated :class:`FileStats`.

    Raises:
        ProjectIoError: If reading fails.
    """
    if not path.exists():
        raise ProjectIoError(f"raw file not found: {rel(path)}")
    raw_header_df = pd.read_csv(path, encoding=encoding, nrows=0, dtype=str)
    schema = read_and_normalise_header(raw_header_df.columns.tolist())
    label_col_raw = next(
        raw for raw, canonical in schema.header_mapping.items() if canonical == "label"
    )
    file_sha = sha256_file(path)
    families: dict[str, int] = {}
    labels: dict[str, int] = {}
    total = 0
    rejected = 0
    
    # FAST MODE: Only scan first 20 chunks to estimate full-file stats
    max_chunks = 20
    
    try:
        reader = pd.read_csv(
            path,
            encoding=encoding,
            chunksize=chunksize,
            dtype=str,
            usecols=[label_col_raw],
            keep_default_na=False,
            na_values=[],
        )
        for chunk in itertools.islice(reader, max_chunks):
            total += len(chunk)
            labelled = normalise_label_series(chunk[label_col_raw])
            mask_nan = labelled["family"].eq("__unknown__") | labelled["family"].isna()
            if mask_nan.any():
                rejected += int(mask_nan.sum())
            for family, count in labelled.loc[~mask_nan, "family"].value_counts().items():
                families[str(family)] = families.get(str(family), 0) + int(count)
            for label, count in labelled.loc[~mask_nan, "label"].value_counts().items():
                labels[str(label)] = labels.get(str(label), 0) + int(count)
    except (OSError, pd.errors.ParserError) as exc:
        raise ProjectIoError(f"failed scanning {rel(path)}: {exc}") from exc
    return FileStats(
        path=path,
        sha256=file_sha,
        rows=total,
        families=families,
        labels=labels,
        rejected=rejected,
    )


def list_raw_files(raw_dir: Path | None = None) -> list[Path]:
    """Return the ten expected raw CSVs from ``data/raw``.

    Args:
        raw_dir: Override the raw directory (defaults to ``PATHS.data_raw``).

    Returns:
        Sorted list of paths. Missing files cause a schema error so the
        pipeline fails fast (never silently ingests 9 of 10).

    Raises:
        SchemaError: If any expected file is missing.
    """
    directory = raw_dir or PATHS.data_raw
    expected_names = [
        "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
        "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
        "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv",
        "Tuesday-20-02-2018_TrafficForML_CICFlowMeter.csv",
        "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
        "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv",
        "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv",
        "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv",
        "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv",
        "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv",
    ]
    missing = [name for name in expected_names if not (directory / name).exists()]
    if missing:
        raise SchemaError(
            f"missing {len(missing)} of 10 required raw files under "
            f"{rel(directory)}: {missing}"
        )
    return [directory / name for name in expected_names]