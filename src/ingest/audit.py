# FILE: src/ingest/audit.py
"""Row-level provenance and ingest audit for CybersecurityEDA.

Produces ``artifacts/ingest_audit.parquet`` — one row per (raw file,
canonical family) pair with counts and provenance — plus a
``.json`` summarising per-file statistics used by the *Ingest & Data
Quality* dashboard page and the ``docs/DATASET.md`` generator.

The audit is *derived from the manifest*, so re-running the audit is cheap
and idempotent.

Synopsis objective served: §4.1 audit — row-level provenance (file, sha256,
family counts) for every one of the ten files.

Side effects: writes ``artifacts/ingest_audit.parquet`` and
``artifacts/ingest_audit.json``.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config.paths import PATHS, rel
from src.ingest.manifest import ManifestEntry, load_manifest
from src.utils.io import write_json, write_parquet
from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import IoError as ProjectIoError

_LOG = get_logger("ingest.audit")

_AUDIT_JSON: Path = PATHS.artifacts / "ingest_audit.json"


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class FileAuditRow:
    """One row of the audit report — one per (file, family) pair.

    Attributes:
        file: Raw file basename.
        path: Repo-relative path.
        sha256: File content hash.
        scenarios: Human-readable scenario string from the manifest.
        family: Coarse family id.
        rows_in_sample: Rows of this family present in the sampled Parquet.
        rows_total_file: Total rows in the raw file (all families).
        share_of_file: ``rows_in_sample / rows_total_file``.
        per_file_cap: The cap applied when sampling (``None`` = no cap).
    """

    file: str
    path: str
    sha256: str
    scenarios: str
    family: str
    rows_in_sample: int
    rows_total_file: int
    share_of_file: float
    per_file_cap: int | None

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with all fields in primitive types.
        """
        return asdict(self)


@dataclass
class AuditReport:
    """Full audit result.

    Attributes:
        generated_at: ISO-8601 UTC timestamp.
        total_files: Number of raw files audited.
        total_rows: Sum of ``rows_total_file`` across files.
        total_rows_sampled: Sum of ``rows_in_sample`` across files.
        families: Sorted list of family ids observed.
        manifest_version: Version of the source manifest.
        rows: Per-(file, family) rows.
    """

    generated_at: str
    total_files: int
    total_rows: int
    total_rows_sampled: int
    families: list[str] = field(default_factory=list)
    manifest_version: int = 0
    rows: list[FileAuditRow] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with ``rows`` expanded to dicts.
        """
        return {
            "generated_at": self.generated_at,
            "total_files": self.total_files,
            "total_rows": self.total_rows,
            "total_rows_sampled": self.total_rows_sampled,
            "families": list(self.families),
            "manifest_version": self.manifest_version,
            "rows": [r.as_dict() for r in self.rows],
        }


# --------------------------------------------------------------------------- #
# Audit build
# --------------------------------------------------------------------------- #
def build_audit() -> AuditReport:
    """Build the ingest audit from the on-disk manifest.

    Returns:
        A populated :class:`AuditReport`.

    Raises:
        ProjectIoError: If the manifest is missing or cannot be parsed.
    """
    with Timer("ingest.audit") as t:
        try:
            manifest = load_manifest()
        except Exception as exc:  # noqa: BLE001
            raise ProjectIoError(f"failed loading manifest: {exc}") from exc
        files = manifest.get("files", [])
        if not isinstance(files, list) or not files:
            raise ProjectIoError("manifest has no files to audit")

        rows: list[FileAuditRow] = []
        families_seen: set[str] = set()
        total_rows = 0
        total_rows_sampled = 0

        for entry in files:
            if not isinstance(entry, dict):
                continue
            manifest_entry = _coerce_entry(entry)
            family_counts = manifest_entry.family_counts or {}
            file_total = manifest_entry.rows_total or 0
            for family, count in family_counts.items():
                families_seen.add(family)
                rows.append(
                    FileAuditRow(
                        file=manifest_entry.basename,
                        path=manifest_entry.path,
                        sha256=manifest_entry.sha256,
                        scenarios=manifest_entry.scenarios,
                        family=family,
                        rows_in_sample=int(count),
                        rows_total_file=int(file_total),
                        share_of_file=(
                            float(count) / float(file_total) if file_total else 0.0
                        ),
                        per_file_cap=manifest_entry.per_file_cap,
                    )
                )
            total_rows += int(file_total)
            total_rows_sampled += int(manifest_entry.rows_kept or 0)

        report = AuditReport(
            generated_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            total_files=len(files),
            total_rows=total_rows,
            total_rows_sampled=total_rows_sampled,
            families=sorted(families_seen),
            manifest_version=int(manifest.get("version", 0)),
            rows=rows,
        )
    _LOG.info(
        "audit built",
        extra={
            "files": report.total_files,
            "rows": len(report.rows),
            "elapsed_seconds": float(t.elapsed or 0.0),
        },
    )
    return report


def _coerce_entry(raw: dict[str, Any]) -> ManifestEntry:
    """Coerce a raw manifest dict into a :class:`ManifestEntry`.

    Args:
        raw: One dict from ``manifest["files"]``.

    Returns:
        The typed :class:`ManifestEntry`, using default values for missing
        optional fields.
    """
    return ManifestEntry(
        basename=str(raw.get("basename", "")),
        path=str(raw.get("path", "")),
        scenarios=str(raw.get("scenarios", "")),
        rows_total=int(raw.get("rows_total", 0)),
        rows_kept=int(raw.get("rows_kept", 0)),
        rows_rejected=int(raw.get("rows_rejected", 0)),
        sha256=str(raw.get("sha256", "")),
        family_counts=dict(raw.get("family_counts", {}) or {}),
        label_counts=dict(raw.get("label_counts", {}) or {}),
        sample_path=raw.get("sample_path"),
        per_file_cap=raw.get("per_file_cap"),
        elapsed_seconds=float(raw.get("elapsed_seconds", 0.0) or 0.0),
    )


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def audit_to_frame(report: AuditReport) -> pd.DataFrame:
    """Convert a report into a tidy DataFrame suitable for Parquet.

    Args:
        report: The :class:`AuditReport`.

    Returns:
        DataFrame with one row per :class:`FileAuditRow`.
    """
    return pd.DataFrame([r.as_dict() for r in report.rows])


def write_audit(report: AuditReport | None = None) -> dict[str, Path]:
    """Persist the audit as Parquet + JSON.

    Args:
        report: Optional pre-built report. If ``None``, calls
            :func:`build_audit`.

    Returns:
        Mapping with ``parquet`` and ``json`` destination paths.

    Side effects:
        Writes ``artifacts/ingest_audit.parquet`` and
        ``artifacts/ingest_audit.json``.
    """
    if report is None:
        report = build_audit()
    df = audit_to_frame(report)
    write_parquet(df, PATHS.artifacts_ingest_audit)
    payload = report.as_dict()
    write_json(payload, _AUDIT_JSON, indent=2)
    _LOG.info(
        "audit written",
        extra={
            "parquet": rel(PATHS.artifacts_ingest_audit),
            "json": rel(_AUDIT_JSON),
            "rows": int(len(df)),
        },
    )
    return {"parquet": PATHS.artifacts_ingest_audit, "json": _AUDIT_JSON}


def load_audit_frame() -> pd.DataFrame:
    """Read the persisted ingest audit Parquet.

    Returns:
        DataFrame with one row per (file, family).

    Raises:
        ProjectIoError: If the audit file is missing.
    """
    path = PATHS.artifacts_ingest_audit
    if not path.exists():
        raise ProjectIoError(f"audit parquet missing: {rel(path)}")
    try:
        return pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        raise ProjectIoError(f"failed reading audit parquet: {exc}") from exc


def audit_summary(report: AuditReport) -> dict[str, Any]:
    """Aggregate per-family row counts across all files.

    Args:
        report: The :class:`AuditReport`.

    Returns:
        Dict with ``total_rows_sampled``, ``family_totals`` (family ->
        row count), and ``files_with_missing_family`` (list of files whose
        sampled families do not cover the manifest's declared families).
    """
    family_totals: dict[str, int] = {}
    for row in report.rows:
        family_totals[row.family] = family_totals.get(row.family, 0) + int(row.rows_in_sample)
    return {
        "total_rows_sampled": report.total_rows_sampled,
        "family_totals": family_totals,
        "families_observed": list(report.families),
    }