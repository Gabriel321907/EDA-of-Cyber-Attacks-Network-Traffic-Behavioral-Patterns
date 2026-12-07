# FILE: pipelines/04_features.py
"""Feature engineering / selection pipeline — 04/09.

Runs the feature stage end-to-end:

1. **Load** the cleaned training and validation frames.
2. **Engineer** derived features on both splits using
   :func:`src.features.engineering.engineer_features` (log transforms,
   ratios, totals).
3. **Rank** features by mutual information against ``label`` on the
   training split.
4. **Walk** a RandomForest down to ``k ∈ {10, 20, 40}`` with RFE.
5. **Prune** the RFE's best set with a Spearman redundancy check, then
   **freeze** the result to ``artifacts/features/selected.json`` and the
   versioned registry.
6. **Persist** the enriched Parquets back to ``data/processed/``.

CLI:

    python pipelines/04_features.py
    python pipelines/04_features.py --rfe-max-rows 50000 --spearman 0.9

Exit code 0 on success; non-zero on any failure. Summary is always
written to ``artifacts/logs/pipeline_04_features.json``.

Synopsis objective served: §4.4 features (engineering, MI, RFE,
selection, redundancy guard).

Side effects: overwrites ``data/processed/train.parquet`` and
``val.parquet`` with engineered features, writes the selected feature
list and the registry version, plus the run summary.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config.paths import PATHS, rel
from src.features.engineering import engineer_features, feature_columns
from src.features.mutual_info import compute_mutual_info, save_mi_ranking
from src.features.registry import activate, list_versions, publish
from src.features.rfe import run_rfe, save_rfe_results
from src.features.selection import save_selection, select_features
from src.utils.io import read_parquet, write_json, write_parquet
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, FeatureError

_LOG = get_logger("pipelines.04_features")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_04_features.json"
TRAIN_PATH: Path = PATHS.data_processed / "train.parquet"
VAL_PATH: Path = PATHS.data_processed / "val.parquet"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class FeatureSummary:
    """Summary of the feature pipeline run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    rfe_max_rows: int = 100_000
    spearman_threshold: float = 0.95
    n_train: int = 0
    n_val: int = 0
    n_features_raw: int = 0
    n_features_engineered: int = 0
    n_features_selected: int = 0
    mi_top_feature: str = ""
    rfe_best_k: int = 0
    rfe_best_macro_f1: float = 0.0
    dropped_redundant: int = 0
    feature_version: str = ""
    selected_path: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "rfe_max_rows": self.rfe_max_rows,
            "spearman_threshold": self.spearman_threshold,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "n_features_raw": self.n_features_raw,
            "n_features_engineered": self.n_features_engineered,
            "n_features_selected": self.n_features_selected,
            "mi_top_feature": self.mi_top_feature,
            "rfe_best_k": self.rfe_best_k,
            "rfe_best_macro_f1": self.rfe_best_macro_f1,
            "dropped_redundant": self.dropped_redundant,
            "feature_version": self.feature_version,
            "selected_path": self.selected_path,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_clean_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned train and val frames."""
    for path in (TRAIN_PATH, VAL_PATH):
        if not path.exists():
            raise CedaError(
                f"cleaned frame not found: {rel(path)}; "
                "run pipelines/02_clean.py first"
            )
    return read_parquet(TRAIN_PATH), read_parquet(VAL_PATH)


def _next_feature_version() -> str:
    """Return the next semver for the frozen feature set."""
    from src.registry.versioning import bump, latest_version

    existing = list_versions()
    if not existing:
        return "0.1.0"
    latest = latest_version(existing)
    if latest is None:
        return "0.1.0"
    return bump(latest, "minor")


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_features(rfe_max_rows: int = 100_000,
                 spearman_threshold: float = 0.95,
                 seed: int | None = None) -> FeatureSummary:
    """Run the feature stage end-to-end."""
    summary = FeatureSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        rfe_max_rows=int(rfe_max_rows),
        spearman_threshold=float(spearman_threshold),
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    set_global_seed(seed)

    with Timer("pipeline.04_features") as total_t:
        train_df, val_df = _load_clean_frames()
        summary.n_train = int(len(train_df))
        summary.n_val = int(len(val_df))
        summary.n_features_raw = int(len(feature_columns(train_df)))
        _LOG.info(
            "clean frames loaded",
            extra={"train": summary.n_train, "val": summary.n_val,
                   "n_features_raw": summary.n_features_raw},
        )

        # 1. Engineer features.
        train_eng = engineer_features(train_df, include_log_transforms=True)
        val_eng = engineer_features(val_df, include_log_transforms=True)
        summary.n_features_engineered = int(len(feature_columns(train_eng.frame)))
        _LOG.info(
            "engineered features",
            extra={
                "train_added": len(train_eng.added),
                "n_features": summary.n_features_engineered,
            },
        )

        # 2. MI ranking.
        try:
            mi = compute_mutual_info(
                train_eng.frame,
                target="label",
                random_state=seed,
                max_rows=int(rfe_max_rows),
            )
            save_mi_ranking(mi)
            summary.mi_top_feature = str(mi.scores.index[0]) if len(mi.scores) else ""
        except FeatureError as exc:
            raise CedaError(f"mutual information failed: {exc}") from exc

        # 3. RFE.
        try:
            rfe = run_rfe(
                train_eng.frame,
                k_values=(10, 20, 40),
                target="label",
                random_state=seed,
                max_rows=int(rfe_max_rows),
            )
            save_rfe_results(rfe)
            summary.rfe_best_k = int(rfe.best_k)
            summary.rfe_best_macro_f1 = float(
                next((p.macro_f1 for p in rfe.points if p.k == rfe.best_k), 0.0)
            )
        except FeatureError as exc:
            raise CedaError(f"RFE failed: {exc}") from exc

        # 4. Selection + Spearman guard.
        try:
            selection = select_features(
                train_eng.frame,
                mi=mi,
                rfe=rfe,
                spearman_threshold=float(spearman_threshold),
                max_rows=int(rfe_max_rows),
                random_state=seed,
            )
            save_selection(selection)
            summary.n_features_selected = len(selection.selected)
            summary.dropped_redundant = len(selection.dropped_redundant)
        except FeatureError as exc:
            raise CedaError(f"feature selection failed: {exc}") from exc

        # 5. Freeze to the versioned registry.
        try:
            version = _next_feature_version()
            publish(
                version=version,
                features=list(selection.selected),
                mi_top_k=int(len(mi.scores)),
                rfe_k=int(rfe.best_k),
                spearman_threshold=float(spearman_threshold),
                notes=f"pipelines/04_features.py — seed={seed}",
            )
            activate(version)
            summary.feature_version = version
            summary.selected_path = rel(
                PATHS.artifacts_features / "versions" / version / "selected.json"
            )
        except FeatureError as exc:
            raise CedaError(f"feature registry failed: {exc}") from exc

        # 6. Persist engineered features (train + val) for downstream stages.
        write_parquet(train_eng.frame, TRAIN_PATH)
        write_parquet(val_eng.frame, VAL_PATH)
        _LOG.info(
            "engineered frames persisted",
            extra={"train": rel(TRAIN_PATH), "val": rel(VAL_PATH)},
        )

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "feature pipeline complete",
        extra={
            "n_selected": summary.n_features_selected,
            "version": summary.feature_version,
            "elapsed": humanize(summary.elapsed_seconds),
        },
    )
    return summary


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run feature engineering, MI, RFE, and redundancy pruning.",
    )
    parser.add_argument("--rfe-max-rows", type=int, default=100_000,
                        help="Max rows used by MI and RFE (default 100000).")
    parser.add_argument("--spearman", type=float, default=0.95,
                        help="Spearman redundancy threshold (default 0.95).")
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
        summary = run_features(
            rfe_max_rows=args.rfe_max_rows,
            spearman_threshold=args.spearman,
            seed=args.seed,
        )
    except CedaError as exc:
        _LOG.exception("feature pipeline failed", extra={"error": str(exc)})
        _write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected feature pipeline failure")
        _write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] Feature stage complete - {summary.n_features_selected} selected, "
        f"version {summary.feature_version}, "
        f"best RFE k={summary.rfe_best_k} (macro-F1 {summary.rfe_best_macro_f1:.4f}), "
        f"{summary.elapsed_seconds:.1f}s"
    )
    print(f"  selected: {summary.selected_path}")
    return 0


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = FeatureSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
        seed=int(args.seed or 1337),
        rfe_max_rows=int(args.rfe_max_rows),
        spearman_threshold=float(args.spearman),
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())