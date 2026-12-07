# FILE: src/ingest/manifest.py
"""Sample manifest builder for CybersecurityEDA.

Writes ``data/samples/manifest.json`` — the single source of truth that
maps every one of the ten raw CSVs to:

* its scenarios (canonical labels present),
* its coarse families,
* its total row count (full-resolution),
* its per-family row counts,
* its SHA-256,
* its sampled Parquet file (if any) and sampling cap.

The manifest is consumed by:

* ``docs/DATASET.md`` generation,
* ``pipelines/02_clean.py`` to know what to concatenate,
* ``pipelines/09_export_artifacts.py`` for provenance,
* the dashboard's *Ingest & Data Quality* page,
* the model registry sidecar metadata.

Synopsis objective served: §2 dataset manifest with file → scenarios →
row count → sha256 for all 10 files.

Side effects: writes ``data/samples/manifest.json``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from config.paths import PATHS, rel
from src.ingest.loader import (
    FileIngestResult,
    FileStats,
    ingest_file,
    list_raw_files,
    scan_file_stats,
)
from src.utils.hash import hash_git_state
from src.utils.io import load_config, write_json
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer

_LOG = get_logger("ingest.manifest")

_MANIFEST_VERSION: int = 2
# Map file basename -> human-readable scenario description used in docs.
_FILE_SCENARIOS: dict[str, str] = {
    "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv": "FTP-BruteForce, SSH-Bruteforce",
    "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv": "DoS-GoldenEye, DoS-Slowloris",
    "Friday-16-02-2018_TrafficForML_CICFlowMeter.csv": "DoS-Hulk, DoS-SlowHTTPTest",
    "Tuesday-20-02-2018_TrafficForML_CICFlowMeter.csv": "DDoS-LOIC-UDP, DDoS-HOIC",
    "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv": "DDoS-HOIC (cont.)",
    "Thursday-22-02-2018_TrafficForML_CICFlowMeter.csv": "Brute Force-Web, Brute Force-XSS, SQL Injection",
    "Friday-23-02-2018_TrafficForML_CICFlowMeter.csv": "Brute Force-Web, XSS, SQLi (cont.)",
    "Wednesday-28-02-2018_TrafficForML_CICFlowMeter.csv": "Infilteration",
    "Thursday-01-03-2018_TrafficForML_CICFlowMeter.csv": "Infilteration (cont.)",
    "Friday-02-03-2018_TrafficForML_CICFlowMeter.csv": "Bot, Botnet",
}


# --------------------------------------------------------------------------- #
# Entry dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ManifestEntry:
    """One row of the manifest — one per raw CSV.

    Attributes:
        basename: Raw CSV filename.
        path: Repo-relative path to the raw file.
        scenarios: Comma-separated scenario string (human-readable).
        rows_total: Full-resolution row count.
        rows_kept: Rows retained in the sample (after cap).
        rows_rejected: Rows rejected during sampling.
        sha256: File content hash.
        family_counts: Per-family counts observed *in the sample*.
        label_counts: Per-label counts observed *in the sample*.
        sample_path: Repo-relative path of the sampled Parquet (or None).
        per_file_cap: The cap applied during sampling (or None).
        elapsed_seconds: Wall-clock cost of scanning/sampling.
    """

    basename: str
    path: str
    scenarios: str
    rows_total: int
    rows_kept: int
    rows_rejected: int
    sha256: str
    family_counts: dict[str, int] = field(default_factory=dict)
    label_counts: dict[str, int] = field(default_factory=dict)
    sample_path: str | None = None
    per_file_cap: int | None = None
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the entry.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Builder
# --------------------------------------------------------------------------- #
def build_manifest(per_file_cap: int | None = None,
                   seed: int | None = None,
                   write: bool = True) -> dict[str, Any]:
    """Scan every raw CSV, optionally produce samples, and emit a manifest.

    Args:
        per_file_cap: Per-class cap passed to :func:`ingest_file`. If ``None``,
            reads the value from ``config/config.yaml:ingest.per_file_sample_cap``.
        seed: Random seed; falls back to ``config.seed.random_state``.
        write: If ``True`` (default), write the manifest to disk.

    Returns:
        The manifest dict.

    Side effects:
        Writes sampled Parquets to ``data/samples/`` if ``per_file_cap`` is
        set. Writes ``data/samples/manifest.json`` when ``write=True``.
    """
    cfg = load_config()
    ingest_cfg = cfg.get("ingest", {})
    if per_file_cap is None:
        per_file_cap = int(ingest_cfg.get("per_file_sample_cap", 0)) or None
    if seed is None:
        seed = int(cfg.get("seed", {}).get("random_state", 1337))
    set_global_seed(seed)

    raw_files = list_raw_files()
    entries: list[ManifestEntry] = []
    totals: dict[str, int] = {"rows_total": 0, "rows_kept": 0, "rows_rejected": 0}

    for raw_path in raw_files:
        sample_target = PATHS.data_samples / (raw_path.stem + ".parquet")
        with Timer(f"manifest:{raw_path.name}") as t:
            stats: FileStats = scan_file_stats(raw_path)
            sample_result: FileIngestResult | None = None
            if per_file_cap is not None:
                sample_result = ingest_file(
                    raw_path,
                    per_file_cap=per_file_cap,
                    sample_out=sample_target,
                    seed=seed,
                )
        family_counts = sample_result.family_counts if sample_result else stats.families
        label_counts = sample_result.label_counts if sample_result else stats.labels
        rows_kept = sample_result.rows_kept if sample_result else stats.rows
        rows_rejected = sample_result.rows_rejected if sample_result else stats.rejected
        entries.append(
            ManifestEntry(
                basename=raw_path.name,
                path=rel(raw_path),
                scenarios=_FILE_SCENARIOS.get(raw_path.name, "unknown"),
                rows_total=stats.rows,
                rows_kept=rows_kept,
                rows_rejected=rows_rejected,
                sha256=stats.sha256,
                family_counts=family_counts,
                label_counts=label_counts,
                sample_path=rel(sample_target) if sample_target.exists() else None,
                per_file_cap=per_file_cap,
                elapsed_seconds=float(t.elapsed or 0.0),
            )
        )
        totals["rows_total"] += stats.rows
        totals["rows_kept"] += rows_kept
        totals["rows_rejected"] += rows_rejected
        _LOG.info(
            "file scanned",
            extra={
                "file": raw_path.name,
                "rows_total": stats.rows,
                "rows_kept": rows_kept,
                "sha256": stats.sha256,
            },
        )

    if len(entries) != 10:
        raise RuntimeError(
            f"manifest built with {len(entries)} files; expected exactly 10"
        )

    manifest: dict[str, Any] = {
        "version": _MANIFEST_VERSION,
        "generated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "seed": seed,
        "per_file_cap": per_file_cap,
        "git": hash_git_state(PATHS.repo_root),
        "files": [e.as_dict() for e in entries],
        "totals": totals,
    }

    if write:
        write_json(manifest, PATHS.sample_manifest, indent=2, sort_keys=False)
        _LOG.info(
            "manifest written",
            extra={"path": rel(PATHS.sample_manifest), "files": len(entries)},
        )
    return manifest


def load_manifest() -> dict[str, Any]:
    """Read the on-disk manifest.

    Returns:
        Parsed manifest dict.

    Raises:
        ProjectIoError: If the manifest is missing or malformed.
    """
    from src.utils.io import read_json

    return read_json(PATHS.sample_manifest)