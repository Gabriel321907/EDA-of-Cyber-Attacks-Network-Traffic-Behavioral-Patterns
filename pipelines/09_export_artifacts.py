# FILE: pipelines/09_export_artifacts.py
"""Artifact export pipeline — 09/09.

Packages everything the API and dashboard need into a single, versioned
bundle under ``artifacts/exports/<timestamp>/``, and writes a
``latest.json`` pointer that the API/dashboard read on startup.

Bundle contents:

* ``manifest.json`` — dataset provenance,
* ``ingest_audit.json`` — row-level provenance,
* ``features/`` — active feature set + versioned selected.json,
* ``models/<family>/<name>/`` — active model versions,
* ``reports/`` — every model card + compare.html + model_summary.json,
* ``figures/`` — every gallery figure,
* ``bundle.json`` — top-level bundle description.

CLI:

    python pipelines/09_export_artifacts.py
    python pipelines/09_export_artifacts.py --skip-figures
    python pipelines/09_export_artifacts.py --destination artifacts/exports

Exit code 0 on success; non-zero on any failure. Summary is written to
``artifacts/logs/pipeline_09_export_artifacts.json``.

Synopsis objective served: reproducible hand-off (dashboard + API
deployment).

Side effects: writes into ``artifacts/exports/``.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from config.paths import PATHS, rel
from src.utils.hash import hash_git_state, sha256_file
from src.utils.io import read_json, write_json
from src.utils.logger import configure_root, get_logger
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError

_LOG = get_logger("pipelines.09_export_artifacts")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_09_export_artifacts.json"
EXPORTS_ROOT: Path = PATHS.artifacts / "exports"
LATEST_POINTER: Path = EXPORTS_ROOT / "latest.json"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ExportSummary:
    """Summary of an export run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    destination: str = ""
    bundle_manifest: str = ""
    n_models: int = 0
    n_figures: int = 0
    n_model_cards: int = 0
    total_size_bytes: int = 0
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "destination": self.destination,
            "bundle_manifest": self.bundle_manifest,
            "n_models": self.n_models,
            "n_figures": self.n_figures,
            "n_model_cards": self.n_model_cards,
            "total_size_bytes": self.total_size_bytes,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_export(destination_root: Path | None = None,
               skip_figures: bool = False,
               include_timestamps: bool = True) -> ExportSummary:
    """Export all deliverables into a versioned bundle."""
    summary = ExportSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    root = destination_root or EXPORTS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    if include_timestamps:
        stamp = _dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
        destination = root / stamp
    else:
        destination = root / "current"
    if destination.exists():
        if include_timestamps:
            raise CedaError(
                f"export destination already exists: {rel(destination)}"
            )
        shutil.rmtree(destination, ignore_errors=True)
    destination.mkdir(parents=True, exist_ok=True)

    with Timer("pipeline.09_export_artifacts") as total_t:
        _require(PATHS.sample_manifest)
        _require(PATHS.artifacts / "ingest_audit.json")
        _require(PATHS.artifacts_features / "active.json")

        files_copied = 0
        total_bytes = 0

        total_bytes += _copy(PATHS.sample_manifest, destination / "manifest.json")
        files_copied += 1
        total_bytes += _copy(
            PATHS.artifacts / "ingest_audit.json",
            destination / "ingest_audit.json",
        )
        files_copied += 1

        features_dest = destination / "features"
        features_dest.mkdir(parents=True, exist_ok=True)
        total_bytes += _copy(
            PATHS.artifacts_features / "active.json",
            features_dest / "active.json",
        )
        files_copied += 1
        active_version = _read_active_feature_version()
        if active_version:
            version_dir = PATHS.artifacts_features / "versions" / active_version
            for entry in _iter_files(version_dir):
                relative = entry.relative_to(version_dir)
                total_bytes += _copy(entry, features_dest / relative)
                files_copied += 1

        models_dest = destination / "models"
        models_dest.mkdir(parents=True, exist_ok=True)
        n_models = 0
        for family_dir in _iter_dirs(PATHS.artifacts_models):
            if family_dir.name == "cleaner":
                continue
            for model_dir in _iter_dirs(family_dir):
                active_ptr = model_dir / "active.json"
                if not active_ptr.exists():
                    continue
                try:
                    active = read_json(active_ptr).get("active")
                except Exception:  # noqa: BLE001
                    continue
                if not active:
                    continue
                version_dir = model_dir / active
                if not version_dir.exists():
                    continue
                relative_model = family_dir.name + "/" + model_dir.name
                target_root = models_dest / relative_model
                target_root.mkdir(parents=True, exist_ok=True)
                total_bytes += _copy(active_ptr, target_root / "active.json")
                files_copied += 1
                for entry in _iter_files(version_dir):
                    relative = entry.relative_to(version_dir)
                    total_bytes += _copy(entry, target_root / "versions" / active / relative)
                    files_copied += 1
                n_models += 1
        summary.n_models = n_models

        reports_dest = destination / "reports"
        reports_dest.mkdir(parents=True, exist_ok=True)
        n_cards = 0
        if PATHS.artifacts_reports.exists():
            for path in PATHS.artifacts_reports.glob("model_card_*.json"):
                total_bytes += _copy(path, reports_dest / path.name)
                files_copied += 1
                n_cards += 1
        for name in (
            "compare.html", "model_summary.json",
            "cleaning_report.json", "cleaning_report.md",
        ):
            source = PATHS.artifacts_reports / name
            if source.exists():
                total_bytes += _copy(source, reports_dest / name)
                files_copied += 1
        summary.n_model_cards = n_cards

        if not skip_figures and PATHS.artifacts_figures.exists():
            figures_dest = destination / "figures"
            figures_dest.mkdir(parents=True, exist_ok=True)
            figure_count = 0
            gallery_path = PATHS.artifacts_figures / "gallery.json"
            if gallery_path.exists():
                total_bytes += _copy(gallery_path, figures_dest / "gallery.json")
                files_copied += 1
                try:
                    payload = read_json(gallery_path)
                    for entry in payload.get("figures", []):
                        for key in ("png_path", "html_path", "fig_json_path"):
                            rel_path = entry.get(key)
                            if not rel_path:
                                continue
                            source = PATHS.repo_root / rel_path
                            if not source.exists():
                                continue
                            relative = Path(rel_path).relative_to("artifacts/figures")
                            total_bytes += _copy(source, figures_dest / relative)
                            files_copied += 1
                            if key == "png_path":
                                figure_count += 1
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("gallery enumeration failed", extra={"error": str(exc)})
            summary.n_figures = figure_count

        bundle = {
            "created_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "git": hash_git_state(PATHS.repo_root),
            "manifest_sha": _sha(PATHS.sample_manifest),
            "feature_version": active_version,
            "n_models": summary.n_models,
            "n_model_cards": summary.n_model_cards,
            "n_figures": summary.n_figures,
            "n_files": files_copied,
            "total_size_bytes": int(total_bytes),
            "skip_figures": bool(skip_figures),
        }
        bundle_path = destination / "bundle.json"
        write_json(bundle, bundle_path, indent=2)
        summary.bundle_manifest = rel(bundle_path)

        try:
            write_json(
                {
                    "latest": rel(destination),
                    "created_at": bundle["created_at"],
                    "git_commit": bundle["git"].get("commit", ""),
                    "manifest_sha": bundle["manifest_sha"],
                },
                LATEST_POINTER,
                indent=2,
            )
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("latest pointer write failed", extra={"error": str(exc)})

    summary.destination = rel(destination)
    summary.total_size_bytes = int(total_bytes)
    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "export complete",
        extra={
            "destination": summary.destination,
            "files": files_copied,
            "size_bytes": summary.total_size_bytes,
            "elapsed": humanize(summary.elapsed_seconds),
        },
    )
    return summary


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _require(path: Path) -> None:
    if not path.exists():
        raise CedaError(
            f"required artifact missing: {rel(path)}; run the earlier pipelines"
        )


def _iter_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_dir())


def _iter_files(root: Path) -> Iterator[Path]:
    if not root.exists():
        return
    for entry in root.rglob("*"):
        if entry.is_file():
            yield entry


def _copy(source: Path, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(source, destination)
    except OSError as exc:
        raise CedaError(
            f"failed copying {rel(source)} -> {rel(destination)}: {exc}"
        ) from exc
    try:
        return int(destination.stat().st_size)
    except OSError:
        return 0


def _sha(path: Path) -> str:
    try:
        return sha256_file(path)
    except Exception:  # noqa: BLE001
        return ""


def _read_active_feature_version() -> str:
    try:
        return str(
            read_json(PATHS.artifacts_features / "active.json").get("active", "")
        )
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export a self-contained bundle of models, figures and reports.",
    )
    parser.add_argument("--destination", type=Path, default=None,
                        help="Parent directory for the bundle (default artifacts/exports).")
    parser.add_argument("--skip-figures", action="store_true",
                        help="Exclude EDA figures from the bundle.")
    parser.add_argument("--no-timestamp", action="store_true",
                        help="Write to <destination>/current/ instead of a timestamped dir.")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Console log level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_root(args.log_level)
    try:
        summary = run_export(
            destination_root=args.destination,
            skip_figures=args.skip_figures,
            include_timestamps=not args.no_timestamp,
        )
    except CedaError as exc:
        _LOG.exception("export failed", extra={"error": str(exc)})
        _write_error_summary(str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected export failure")
        _write_error_summary(str(exc))
        return 1
    print(
        f"[OK] Export complete - {summary.n_models} model(s), "
        f"{summary.n_model_cards} model card(s), "
        f"{summary.n_figures} figure(s), "
        f"{summary.total_size_bytes / 1024 / 1024:.1f} MiB"
    )
    print(f"  destination: {summary.destination}")
    print(f"  manifest:    {summary.bundle_manifest}")
    return 0


def _write_error_summary(message: str) -> None:
    summary = ExportSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())