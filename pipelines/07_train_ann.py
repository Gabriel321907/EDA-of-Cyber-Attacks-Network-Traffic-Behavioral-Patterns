# FILE: pipelines/07_train_ann.py
"""ANN training pipeline — 07/09.

Trains both ANN backends (sklearn MLP and Keras MLP) end-to-end and
publishes whichever variant wins the metric gate.

Steps:

1. **Load** ``data/processed/train.parquet`` and ``val.parquet`` plus the
   active feature list.
2. **Train** each backend via :func:`src.ann.train.train_ann`.
3. **Evaluate** each backend on the external validation split.
4. **Publish** each backend to the registry and let the promotion gate
   decide which one becomes active.
5. **Write** a model card per backend.
6. **Persist** a run summary.

CLI:

    python pipelines/07_train_ann.py
    python pipelines/07_train_ann.py --backends sklearn keras --cv-folds 3

Exits non-zero on any failure. A single backend failing does not abort
the other — its result is recorded with ``error`` set.

Synopsis objective served: §4.7 ANN (training, evaluation, registry).

Side effects: writes ANN artifacts, model cards, active pointers, and
the run summary.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.ann.train import load_ann, train_ann
from src.eval.metrics import classification_metrics
from src.eval.report_card import build_and_write
from src.features.registry import load_active_features
from src.registry.model_store import ModelStore
from src.registry.versioning import next_version
from src.utils.io import read_parquet, write_json
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, FeatureError, ModelError, RegistryError

_LOG = get_logger("pipelines.07_train_ann")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_07_train_ann.json"
TRAIN_PATH: Path = PATHS.data_processed / "train.parquet"
VAL_PATH: Path = PATHS.data_processed / "val.parquet"

_FAMILY: str = "ann"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class BackendResult:
    """Per-backend training/evaluation record."""

    backend: str
    version: str = ""
    status: str = "ok"
    message: str = ""
    n_features: int = 0
    n_train: int = 0
    n_val: int = 0
    accuracy: float = 0.0
    macro_f1: float = 0.0
    promoted: bool = False
    model_dir: str = ""
    model_card_json: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "version": self.version,
            "status": self.status,
            "message": self.message,
            "n_features": self.n_features,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "accuracy": self.accuracy,
            "macro_f1": self.macro_f1,
            "promoted": self.promoted,
            "model_dir": self.model_dir,
            "model_card_json": self.model_card_json,
        }


@dataclass
class ANNTrainSummary:
    """Summary of an ANN training run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    results: list[BackendResult] = field(default_factory=list)
    best_backend: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "results": [r.as_dict() for r in self.results],
            "best_backend": self.best_backend,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the cleaned/engineered train and val frames."""
    for path in (TRAIN_PATH, VAL_PATH):
        if not path.exists():
            raise CedaError(
                f"processed frame not found: {rel(path)}; "
                "run pipelines/02_clean.py and pipelines/04_features.py first"
            )
    return read_parquet(TRAIN_PATH), read_parquet(VAL_PATH)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_training(backends: Sequence[str] = ("sklearn", "keras"),
                 version: str | None = None,
                 cv_folds: int = 5,
                 max_rows: int | None = 200_000,
                 seed: int | None = None) -> ANNTrainSummary:
    """Train, evaluate, register, and publish the ANN backends."""
    summary = ANNTrainSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    set_global_seed(seed)

    store = ModelStore()
    with Timer("pipeline.07_train_ann") as total_t:
        train_df, val_df = _load_frames()
        try:
            feature_list = load_active_features()
        except FeatureError as exc:
            raise CedaError(
                f"active feature set not available: {exc}; "
                "run pipelines/04_features.py first"
            ) from exc

        for backend in backends:
            result = BackendResult(backend=backend)
            try:
                backend_version = version or next_version(
                    store, family=_FAMILY, name=backend, policy="minor",
                )
            except RegistryError as exc:
                result.status = "error"
                result.message = f"version resolution failed: {exc}"
                summary.results.append(result)
                continue
            result.version = backend_version
            try:
                _run_one_backend(
                    backend=backend,
                    version=backend_version,
                    train_df=train_df,
                    val_df=val_df,
                    feature_list=feature_list,
                    cv_folds=int(cv_folds),
                    max_rows=max_rows,
                    seed=int(seed),
                    store=store,
                    result=result,
                )
            except (CedaError, ModelError, RegistryError) as exc:
                _LOG.exception(
                    "backend training failed",
                    extra={"backend": backend, "error": str(exc)},
                )
                result.status = "error"
                result.message = str(exc)
            except Exception as exc:  # noqa: BLE001
                _LOG.exception("unexpected backend failure")
                result.status = "error"
                result.message = str(exc)
            summary.results.append(result)

    if not summary.results:
        summary.status = "error"
        summary.message = "no backend was attempted"
    elif all(r.status == "error" for r in summary.results):
        summary.status = "error"
        summary.message = "all backends failed"
    elif any(r.status == "error" for r in summary.results):
        summary.status = "partial"
    ok = [r for r in summary.results if r.status == "ok"]
    if ok:
        summary.best_backend = max(ok, key=lambda r: r.macro_f1).backend

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "ANN training pipeline complete",
        extra={
            "status": summary.status,
            "best_backend": summary.best_backend,
            "elapsed": humanize(summary.elapsed_seconds),
        },
    )
    return summary


def _run_one_backend(backend: str,
                     version: str,
                     train_df: pd.DataFrame,
                     val_df: pd.DataFrame,
                     feature_list: list[str],
                     cv_folds: int,
                     max_rows: int | None,
                     seed: int,
                     store: ModelStore,
                     result: BackendResult) -> None:
    """Train, evaluate, publish and card a single backend."""
    training = train_ann(
        train_df,
        backend=backend,
        feature_columns=feature_list,
        version=version,
        cv_folds=int(cv_folds),
        random_state=seed,
        max_rows=max_rows,
    )
    result.n_features = int(training.n_features)
    result.n_train = int(training.n_rows)
    result.n_val = int(len(val_df))

    loaded = load_ann(backend=backend, version=version)
    X_val = val_df[feature_list].astype("float32").fillna(0.0).to_numpy()
    proba = loaded.model.predict_proba(X_val)
    classes = list(loaded.model.classes)
    predicted = np.argmax(proba, axis=1)
    y_pred = [classes[int(i)] for i in predicted]
    y_true = val_df["label"].astype(str).tolist()
    metrics = classification_metrics(
        y_true=y_true, y_pred=y_pred, probabilities=proba, classes=classes,
    )
    result.accuracy = float(metrics.accuracy)
    result.macro_f1 = float(metrics.macro_f1)

    model_dir = PATHS.artifacts_models / _FAMILY / backend / version
    _publish_dir(
        store=store,
        backend=backend,
        version=version,
        source=model_dir,
        metrics={
            "accuracy": metrics.accuracy,
            "macro_f1": metrics.macro_f1,
            "weighted_f1": metrics.weighted_f1,
            "mcc": metrics.mcc,
        },
        params=training.config,
    )
    result.model_dir = rel(model_dir)

    try:
        result.promoted = bool(
            store.promote(family=_FAMILY, name=backend, version=version)
        )
    except RegistryError as exc:
        _LOG.warning(
            "promotion gate failed",
            extra={"backend": backend, "error": str(exc)},
        )

    card = build_and_write(
        name=backend,
        version=version,
        family="ann",
        metrics={
            "accuracy": metrics.accuracy,
            "macro_f1": metrics.macro_f1,
            "weighted_f1": metrics.weighted_f1,
            "mcc": metrics.mcc,
        },
        per_class=metrics.per_class,
        confusion=metrics.confusion,
        latency={},
        trained_at=training.trained_at,
        training_config=training.config,
        notes=f"ANN ({backend}) trained by pipelines/07_train_ann.py",
        refresh_compare=False,
    )
    result.model_card_json = rel(PATHS.artifacts_reports / f"model_card_{card.name}.json")


def _publish_dir(store: ModelStore,
                 backend: str,
                 version: str,
                 source: Path,
                 metrics: dict[str, float],
                 params: dict[str, Any]) -> None:
    """Publish ``source`` to the registry via a staging directory."""
    if not source.exists():
        raise CedaError(f"artifact directory not found: {rel(source)}")
    target = store.version_dir(_FAMILY, backend, version)
    if source.resolve() == target.resolve():
        if (source / "metadata.json").exists():
            raise RegistryError(
                f"refusing to overwrite registered version {_FAMILY}/{backend}/{version}"
            )
        with tempfile.TemporaryDirectory(
            prefix=f".staging_ann_{backend}_", dir=str(source.parent),
        ) as staging:
            staged_source = Path(staging) / "model"
            shutil.move(str(source), str(staged_source))
            try:
                store.publish(
                    family=_FAMILY,
                    name=backend,
                    version=version,
                    staging_dir=staged_source,
                    metrics=metrics,
                    params=params,
                    notes="pipelines/07_train_ann.py",
                )
            except Exception:
                if not source.exists() and staged_source.exists():
                    shutil.move(str(staged_source), str(source))
                raise
        return
    with tempfile.TemporaryDirectory(prefix=f".staging_ann_{backend}_") as staging:
        staging_path = Path(staging)
        for entry in source.rglob("*"):
            if not entry.is_file():
                continue
            relative = entry.relative_to(source)
            target = staging_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry, target)
        store.publish(
            family=_FAMILY,
            name=backend,
            version=version,
            staging_dir=staging_path,
            metrics=metrics,
            params=params,
            notes="pipelines/07_train_ann.py",
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the ANN backends (sklearn + Keras).",
    )
    parser.add_argument("--backends", nargs="+", default=["sklearn", "keras"],
                        choices=["sklearn", "keras"],
                        help="Backends to train.")
    parser.add_argument("--version", type=str, default=None,
                        help="Optional explicit semver; defaults to next minor per backend.")
    parser.add_argument("--cv-folds", type=int, default=5,
                        help="Number of stratified CV folds (default 5).")
    parser.add_argument("--max-rows", type=int, default=200_000,
                        help="Max training rows (default 200000).")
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
        summary = run_training(
            backends=tuple(args.backends),
            version=args.version,
            cv_folds=args.cv_folds,
            max_rows=args.max_rows,
            seed=args.seed,
        )
    except CedaError as exc:
        _LOG.exception("ANN training failed", extra={"error": str(exc)})
        _write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected ANN training failure")
        _write_error_summary(args, str(exc))
        return 1
    for result in summary.results:
        if result.status == "ok":
            print(
                f"[OK] {result.backend}: v{result.version}, "
                f"macro-F1 {result.macro_f1:.4f}, "
                f"{'promoted' if result.promoted else 'not promoted'}"
            )
        else:
            print(f"[ERROR] {result.backend}: {result.message}")
    if summary.best_backend:
        print(f"  best backend: {summary.best_backend}")
    return 0 if summary.status in ("ok", "partial") else 1


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = ANNTrainSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
        seed=int(args.seed or 1337),
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())