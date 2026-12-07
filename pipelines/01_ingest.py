# FILE: pipelines/01_ingest.py
"""Ingest pipeline — 01/09.

Entry point for the first stage of the CybersecurityEDA pipeline. Runs the
complete ingest sequence across all ten CSE-CIC-IDS2018 CSVs:

1. **Validate** that all ten raw files are present in ``data/raw/``
   (``src.ingest.loader.list_raw_files`` raises if any is missing).
2. **Scan** each file at full resolution to collect per-file row counts,
   per-family counts and per-label counts (``scan_file_stats``).
3. **Sample** each file to a per-class cap (from
   ``config/config.yaml:ingest.per_file_sample_cap``), producing one
   Parquet per file in ``data/samples/`` (``ingest_file``).
4. **Dedupe** each sampled Parquet by stable row hash
   (``src.ingest.dedupe.dedupe_files``).
5. **Build** ``data/samples/manifest.json`` with file → scenarios → row
   count → sha256 (``src.ingest.manifest.build_manifest``).
6. **Audit** row-level provenance and write
   ``artifacts/ingest_audit.parquet`` + ``.json``
   (``src.ingest.audit.write_audit``).

CLI:

    python pipelines/01_ingest.py
    python pipelines/01_ingest.py --per-file-cap 100000 --seed 42
    python pipelines/01_ingest.py --skip-dedupe --skip-audit

Exit code 0 on success, non-zero on any failure. All failures are logged
through the structured logger so the summary file still describes what
went wrong.

Synopsis objective served: §4.1 ingest + §2 dataset facts (all 10 files
must be ingested).

Side effects: writes ``data/samples/*.parquet``, the sample manifest, the
ingest audit files and a run summary under ``artifacts/logs/``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.paths import PATHS, rel
from src.ingest.audit import audit_summary, build_audit, write_audit
from src.ingest.dedupe import dedupe_files, list_sample_files
from src.ingest.loader import list_raw_files
from src.ingest.manifest import build_manifest
from src.utils.io import load_config, write_json
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError

_LOG = get_logger("pipelines.01_ingest")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_01_ingest.json"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class IngestSummary:
    """Summary of an ingest run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    per_file_cap: int | None = None
    n_raw_files: int = 0
    n_sample_files: int = 0
    total_rows_kept: int = 0
    total_rows_rejected: int = 0
    dedupe_reports: list[dict[str, Any]] = field(default_factory=list)
    audit_path: str = ""
    manifest_path: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "per_file_cap": self.per_file_cap,
            "n_raw_files": self.n_raw_files,
            "n_sample_files": self.n_sample_files,
            "total_rows_kept": self.total_rows_kept,
            "total_rows_rejected": self.total_rows_rejected,
            "dedupe_reports": self.dedupe_reports,
            "audit_path": self.audit_path,
            "manifest_path": self.manifest_path,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_ingest(per_file_cap: int | None = None,
               seed: int | None = None,
               skip_dedupe: bool = False,
               skip_audit: bool = False) -> IngestSummary:
    """Run the ingest stage end-to-end."""
    started = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary = IngestSummary(started_at=started)

    cfg = load_config()
    ingest_cfg = cfg.get("ingest", {}) or {}
    if per_file_cap is None:
        per_file_cap = int(ingest_cfg.get("per_file_sample_cap", 0)) or None
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    summary.per_file_cap = per_file_cap

    set_global_seed(seed)

    with Timer("pipeline.01_ingest") as total_t:
        # 1. Validate raw files exist.
        raw_files = list_raw_files()
        if len(raw_files) != 10:
            raise CedaError(
                f"ingest requires exactly 10 raw files; found {len(raw_files)}"
            )
        summary.n_raw_files = len(raw_files)
        _LOG.info("raw files resolved", extra={"n": len(raw_files)})

        # 2-3. Build manifest (scan + sample each file).
        _LOG.info("building manifest and sampling raw files")
        manifest = build_manifest(per_file_cap=per_file_cap, seed=seed, write=True)
        summary.manifest_path = rel(PATHS.sample_manifest)
        totals = manifest.get("totals", {}) or {}
        summary.total_rows_kept = int(totals.get("rows_kept", 0))
        summary.total_rows_rejected = int(totals.get("rows_rejected", 0))
        _LOG.info(
            "manifest built",
            extra={
                "files": len(manifest.get("files", [])),
                "rows_kept": summary.total_rows_kept,
                "rows_rejected": summary.total_rows_rejected,
            },
        )

        # 4. Dedupe sample files (in place).
        sample_files = list_sample_files()
        summary.n_sample_files = len(sample_files)
        if not skip_dedupe and sample_files:
            _LOG.info("deduplicating samples", extra={"n_files": len(sample_files)})
            reports = dedupe_files(sample_files, in_place=True)
            summary.dedupe_reports = [r.as_dict() for r in reports]

        # 5. Audit.
        if not skip_audit:
            _LOG.info("building ingest audit")
            audit = build_audit()
            paths = write_audit(audit)
            summary.audit_path = rel(paths["parquet"])
            summary_audit = audit_summary(audit)
            _LOG.info(
                "audit complete",
                extra={"families": summary_audit.get("families_observed", [])},
            )

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "ingest pipeline complete",
        extra={
            "elapsed": humanize(summary.elapsed_seconds),
            "summary": rel(SUMMARY_PATH),
        },
    )
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Ingest the 10 CSE-CIC-IDS2018 CSVs into data/samples/.",
    )
    parser.add_argument("--per-file-cap", type=int, default=None,
                        help="Per-class sample cap per file (default from config).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default from config).")
    parser.add_argument("--skip-dedupe", action="store_true",
                        help="Skip the dedupe pass.")
    parser.add_argument("--skip-audit", action="store_true",
                        help="Skip the audit stage.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Console log level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_root(args.log_level)
    try:
        summary = run_ingest(
            per_file_cap=args.per_file_cap,
            seed=args.seed,
            skip_dedupe=args.skip_dedupe,
            skip_audit=args.skip_audit,
        )
    except CedaError as exc:
        _LOG.exception("ingest failed", extra={"error": str(exc)})
        _safe_write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected ingest failure")
        _safe_write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] Ingest complete - {summary.n_sample_files} samples, "
        f"{summary.total_rows_kept:,} rows kept, "
        f"{summary.elapsed_seconds:.1f}s elapsed"
    )
    if summary.manifest_path:
        print(f"  manifest: {summary.manifest_path}")
    if summary.audit_path:
        print(f"  audit:    {summary.audit_path}")
    return 0


def _safe_write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = IngestSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
        seed=int(args.seed or 1337),
        per_file_cap=args.per_file_cap,
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())