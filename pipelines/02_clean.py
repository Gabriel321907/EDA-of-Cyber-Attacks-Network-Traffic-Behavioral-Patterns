# FILE: pipelines/02_clean.py
"""Cleaning pipeline — 02/09.

Runs the cleaning stage end-to-end:

1. **Load** every sampled Parquet from ``data/samples/`` (produced by
   ``pipelines/01_ingest.py``) and concatenate them into a single frame.
   The sample manifest is required and must report exactly 10 files.
2. **Deterministic train/val split** on ``label`` using the project seed.
3. **Fit** the :class:`src.cleaning.cleaner.Cleaner` on the training split
   (drop non-feature columns, replace ±inf, median impute per family, drop
   constant columns, compute outlier flags, fit the scaler, stratify to
   the per-class cap).
4. **Transform** both splits with the fitted cleaner (scaler reused,
   imputation reused).
5. **Persist**:
   * ``data/processed/train.parquet`` and ``data/processed/val.parquet``
     (cleaned features + ``label`` + ``family``),
   * ``artifacts/models/cleaner/cleaner.joblib`` (the fitted cleaner),
   * ``artifacts/reports/cleaning_report.json`` and ``.md``.

CLI:

    python pipelines/02_clean.py
    python pipelines/02_clean.py --val-frac 0.15 --per-class-cap 100000

Exits non-zero on any failure; writes
``artifacts/logs/pipeline_02_clean.json`` in either case.

Synopsis objective served: §4.2 cleaning.

Side effects: writes the cleaned Parquets, the cleaner bundle and the
report files.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.cleaning.cleaner import Cleaner, save_cleaner_state
from src.cleaning.constants import PER_CLASS_CAP
from src.cleaning.report import write_cleaning_report
from src.ingest.manifest import load_manifest
from src.utils.io import read_parquet, write_json, write_parquet
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, CleaningError

_LOG = get_logger("pipelines.02_clean")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_02_clean.json"
TRAIN_PATH: Path = PATHS.data_processed / "train.parquet"
VAL_PATH: Path = PATHS.data_processed / "val.parquet"
CLEANER_DIR: Path = PATHS.artifacts_models / "cleaner"
CLEANER_PATH: Path = CLEANER_DIR / "cleaner.joblib"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class CleanSummary:
    """Summary of a cleaning run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    val_frac: float = 0.2
    per_class_cap: int = PER_CLASS_CAP
    n_files: int = 0
    n_rows_total: int = 0
    n_train: int = 0
    n_val: int = 0
    n_features: int = 0
    train_path: str = ""
    val_path: str = ""
    cleaner_path: str = ""
    report_json: str = ""
    report_md: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "val_frac": self.val_frac,
            "per_class_cap": self.per_class_cap,
            "n_files": self.n_files,
            "n_rows_total": self.n_rows_total,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_features": self.n_features,
            "train_path": self.train_path,
            "val_path": self.val_path,
            "cleaner_path": self.cleaner_path,
            "report_json": self.report_json,
            "report_md": self.report_md,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_sample_files() -> pd.DataFrame:
    """Load and concatenate every Parquet sample file.

    Returns:
        The concatenated DataFrame.

    Raises:
        CedaError: If the sample manifest is missing, does not describe
            exactly 10 files, or no sample Parquet is present.
    """
    try:
        manifest = load_manifest()
    except Exception as exc:  # noqa: BLE001
        raise CedaError(
            "sample manifest not found; run pipelines/01_ingest.py first"
        ) from exc
    files = manifest.get("files") or []
    if len(files) != 10:
        raise CedaError(
            f"manifest describes {len(files)} files; expected exactly 10"
        )
    paths = [
        PATHS.repo_root / entry["sample_path"]
        for entry in files
        if isinstance(entry, dict) and entry.get("sample_path")
    ]
    if not paths:
        raise CedaError("no sample Parquet files listed in the manifest")
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise CedaError(
            f"{len(missing)} sample Parquet file(s) missing; re-run pipelines/01_ingest.py"
        )
    frames: list[pd.DataFrame] = []
    for path in paths:
        try:
            frames.append(read_parquet(path))
        except Exception as exc:  # noqa: BLE001
            raise CedaError(f"failed reading {rel(path)}: {exc}") from exc
    return pd.concat(frames, ignore_index=True)


def _split(df: pd.DataFrame,
           val_frac: float,
           seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministically split ``df`` into train/val stratified on label.

    Args:
        df: Concatenated frame.
        val_frac: Validation fraction in ``[0.05, 0.5]``.
        seed: Random seed.

    Returns:
        Tuple ``(train_df, val_df)``.

    Raises:
        CedaError: If the split is impossible (each class has <2 rows).
    """
    if not 0.05 <= float(val_frac) <= 0.5:
        raise CedaError(f"val_frac must be in [0.05, 0.5]; got {val_frac}")
    if "label" not in df.columns:
        raise CedaError("training frame has no 'label' column")
    rng = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []
    for label, group in df.groupby("label", sort=False):
        idx = group.index.to_numpy(copy=True)
        if len(idx) < 2:
            raise CedaError(
                f"label {label!r} has fewer than 2 rows; cannot split"
            )
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * float(val_frac))))
        val_indices.append(np.sort(idx[:n_val]))
        train_indices.append(np.sort(idx[n_val:]))
    train = df.loc[np.concatenate(train_indices)].reset_index(drop=True)
    val = df.loc[np.concatenate(val_indices)].reset_index(drop=True)
    return train, val


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_clean(val_frac: float = 0.2,
              per_class_cap: int | None = None,
              seed: int | None = None) -> CleanSummary:
    """Run the cleaning stage end-to-end."""
    summary = CleanSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    summary.val_frac = float(val_frac)
    if per_class_cap is None:
        per_class_cap = int(PER_CLASS_CAP)
    summary.per_class_cap = int(per_class_cap)

    set_global_seed(seed)

    with Timer("pipeline.02_clean") as total_t:
        df = _load_sample_files()
        summary.n_files = 10
        summary.n_rows_total = int(len(df))
        _LOG.info(
            "concatenated samples",
            extra={"files": summary.n_files, "rows": summary.n_rows_total},
        )

        train_raw, val_raw = _split(df, val_frac, seed)
        _LOG.info(
            "split",
            extra={"train": len(train_raw), "val": len(val_raw)},
        )

        cleaner: Cleaner = Cleaner().fit(
            train_raw,
            random_state=seed,
            per_class_cap=int(per_class_cap),
        )
        if not cleaner.feature_columns:
            raise CleaningError("cleaner produced no features")

        train_clean = cleaner.transform(train_raw, scale=True)
        val_clean = cleaner.transform(val_raw, scale=True)
        summary.n_train = int(len(train_clean))
        summary.n_val = int(len(val_clean))
        summary.n_features = int(len(cleaner.feature_columns))

        write_parquet(train_clean, TRAIN_PATH)
        write_parquet(val_clean, VAL_PATH)
        CLEANER_DIR.mkdir(parents=True, exist_ok=True)
        save_cleaner_state(cleaner, CLEANER_PATH)
        report_paths = write_cleaning_report(cleaner.report)

        summary.train_path = rel(TRAIN_PATH)
        summary.val_path = rel(VAL_PATH)
        summary.cleaner_path = rel(CLEANER_PATH)
        summary.report_json = rel(report_paths["json"])
        summary.report_md = rel(report_paths["markdown"])

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "clean pipeline complete",
        extra={
            "elapsed": humanize(summary.elapsed_seconds),
            "summary": rel(SUMMARY_PATH),
            "n_train": summary.n_train,
            "n_val": summary.n_val,
        },
    )
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Clean the sampled data into train/val Parquets.",
    )
    parser.add_argument("--val-frac", type=float, default=0.2,
                        help="Validation fraction (default 0.2).")
    parser.add_argument("--per-class-cap", type=int, default=None,
                        help="Per-class cap after cleaning (default from config).")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed (default from config).")
    parser.add_argument("--log-level", default="INFO",
                        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        help="Console log level.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    configure_root(args.log_level)
    try:
        summary = run_clean(
            val_frac=args.val_frac,
            per_class_cap=args.per_class_cap,
            seed=args.seed,
        )
    except (CedaError, CleaningError) as exc:
        _LOG.exception("clean failed", extra={"error": str(exc)})
        _write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected clean failure")
        _write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] Clean complete - {summary.n_train:,} train / {summary.n_val:,} val, "
        f"{summary.n_features} features, {summary.elapsed_seconds:.1f}s"
    )
    print(f"  train:  {summary.train_path}")
    print(f"  val:    {summary.val_path}")
    print(f"  cleaner:{summary.cleaner_path}")
    print(f"  report: {summary.report_json}")
    return 0


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = CleanSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
        seed=int(args.seed or 1337),
        val_frac=float(args.val_frac),
        per_class_cap=int(args.per_class_cap or PER_CLASS_CAP),
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())