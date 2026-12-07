# FILE: pipelines/06_train_deep.py
"""Deep-model training pipeline — 06/09.

Trains both deep models end-to-end:

1. **Load** ``data/processed/train.parquet`` and ``val.parquet`` plus the
   active feature list.
2. **Train** the CNN-LSTM classifier and the benign autoencoder via
   :func:`src.deep.train.train_deep`.
3. **Evaluate** both models on the external validation split.
4. **Publish** both artifacts to the versioned registry and promote the
   CNN-LSTM only if its macro-F1 beats the active version.
5. **Write** two model cards (CNN-LSTM and autoencoder).
6. **Persist** a run summary at ``artifacts/logs/pipeline_06_train_deep.json``.

CLI:

    python pipelines/06_train_deep.py
    python pipelines/06_train_deep.py --cnn-epochs 20 --ae-epochs 15

Exits non-zero on any failure.

Synopsis objective served: §4.6 Deep (training, evaluation, registry,
model cards).

Side effects: writes the deep-model artifacts, evaluation report, model
cards and the run summary.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import shutil
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from config.paths import PATHS, rel
from src.deep.evaluate import (
    evaluate_autoencoder,
    evaluate_cnn_lstm,
    write_evaluation_report,
)
from src.deep.train import load_deep_models, train_deep
from src.eval.report_card import build_and_write
from src.features.registry import load_active_features
from src.registry.model_store import ModelStore
from src.registry.versioning import next_version
from src.utils.io import read_parquet, write_json
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, FeatureError, ModelError, RegistryError

_LOG = get_logger("pipelines.06_train_deep")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_06_train_deep.json"
TRAIN_PATH: Path = PATHS.data_processed / "train.parquet"
VAL_PATH: Path = PATHS.data_processed / "val.parquet"

_FAMILY: str = "deep"
_CNN_NAME: str = "cnn_lstm"
_AE_NAME: str = "autoencoder"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class DeepTrainSummary:
    """Summary of the deep-model training pipeline."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    version: str = ""
    n_features: int = 0
    n_train: int = 0
    n_val: int = 0
    cnn_macro_f1: float = 0.0
    ae_roc_auc: float | None = None
    ae_threshold: float = 0.0
    promoted: bool = False
    cnn_model_dir: str = ""
    ae_model_dir: str = ""
    cnn_card_json: str = ""
    ae_card_json: str = ""
    evaluation_report: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "version": self.version,
            "n_features": self.n_features,
            "n_train": self.n_train,
            "n_val": self.n_val,
            "cnn_macro_f1": self.cnn_macro_f1,
            "ae_roc_auc": (None if self.ae_roc_auc is None else float(self.ae_roc_auc)),
            "ae_threshold": self.ae_threshold,
            "promoted": self.promoted,
            "cnn_model_dir": self.cnn_model_dir,
            "ae_model_dir": self.ae_model_dir,
            "cnn_card_json": self.cnn_card_json,
            "ae_card_json": self.ae_card_json,
            "evaluation_report": self.evaluation_report,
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
def run_training(version: str | None = None,
                 cnn_epochs: int | None = 30,
                 ae_epochs: int | None = 25,
                 batch_size: int = 512,
                 val_size: float = 0.2,
                 max_rows: int | None = 300_000,
                 oversample: bool = False,
                 seed: int | None = None) -> DeepTrainSummary:
    """Train, evaluate, register and publish the deep models."""
    summary = DeepTrainSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    set_global_seed(seed)

    store = ModelStore()
    try:
        if version is None:
            version = next_version(store, family=_FAMILY, name=_CNN_NAME, policy="minor")
    except RegistryError as exc:
        raise CedaError(f"failed computing next version: {exc}") from exc
    summary.version = str(version)

    with Timer("pipeline.06_train_deep") as total_t:
        train_df, val_df = _load_frames()
        try:
            feature_list = load_active_features()
        except FeatureError as exc:
            raise CedaError(
                f"active feature set not available: {exc}; "
                "run pipelines/04_features.py first"
            ) from exc
        summary.n_features = len(feature_list)

        training_result = train_deep(
            train_df,
            feature_columns=feature_list,
            version=version,
            random_state=seed,
            cnn_epochs=cnn_epochs,
            ae_epochs=ae_epochs,
            batch_size=batch_size,
            val_size=val_size,
            oversample=oversample,
            max_rows=max_rows,
        )
        summary.n_train = int(training_result.cnn_lstm.n_train)
        summary.n_val = int(training_result.cnn_lstm.n_val)

        try:
            loaded = load_deep_models(version=version)
        except ModelError as exc:
            raise CedaError(f"failed loading trained deep models: {exc}") from exc

        cnn_metrics = evaluate_cnn_lstm(
            loaded.cnn_lstm, val_df, feature_columns=feature_list,
        )
        ae_metrics = evaluate_autoencoder(
            loaded.autoencoder, val_df, feature_columns=feature_list,
        )
        summary.cnn_macro_f1 = float(cnn_metrics.macro_f1)
        summary.ae_roc_auc = ae_metrics.roc_auc
        summary.ae_threshold = float(ae_metrics.threshold)

        eval_path = write_evaluation_report(cnn_metrics, ae_metrics, version=version)
        summary.evaluation_report = rel(eval_path)

        cnn_dir = PATHS.artifacts_models / _FAMILY / _CNN_NAME / version
        ae_dir = PATHS.artifacts_models / _FAMILY / _AE_NAME / version
        try:
            _publish_dir(
                store, _FAMILY, _CNN_NAME, version, cnn_dir,
                metrics={
                    "accuracy": cnn_metrics.accuracy,
                    "macro_f1": cnn_metrics.macro_f1,
                    "weighted_f1": cnn_metrics.weighted_f1,
                    "mcc": cnn_metrics.mcc,
                    "roc_auc_macro": cnn_metrics.roc_auc_macro or 0.0,
                },
                params={"history": training_result.cnn_lstm.history},
            )
            _publish_dir(
                store, _FAMILY, _AE_NAME, version, ae_dir,
                metrics={
                    "roc_auc": ae_metrics.roc_auc or 0.0,
                    "pr_auc": ae_metrics.pr_auc or 0.0,
                    "best_f1": ae_metrics.best_f1,
                    "threshold": float(ae_metrics.threshold),
                },
                params={"error_distribution": training_result.autoencoder.error_distribution},
            )
        except RegistryError as exc:
            raise CedaError(f"registry publish failed: {exc}") from exc
        summary.cnn_model_dir = rel(cnn_dir)
        summary.ae_model_dir = rel(ae_dir)

        try:
            summary.promoted = bool(
                store.promote(family=_FAMILY, name=_CNN_NAME, version=version)
            )
            store.promote(family=_FAMILY, name=_AE_NAME, version=version)
        except RegistryError as exc:
            _LOG.warning("promotion gate failed", extra={"error": str(exc)})

        cnn_card = build_and_write(
            name=_CNN_NAME,
            version=version,
            family="deep",
            metrics={
                "accuracy": cnn_metrics.accuracy,
                "macro_f1": cnn_metrics.macro_f1,
                "weighted_f1": cnn_metrics.weighted_f1,
                "mcc": cnn_metrics.mcc,
                "roc_auc_macro": cnn_metrics.roc_auc_macro or 0.0,
            },
            per_class=cnn_metrics.per_class,
            confusion=cnn_metrics.confusion,
            latency=cnn_metrics.latency,
            trained_at=training_result.cnn_lstm.trained_at,
            training_config={"history": training_result.cnn_lstm.history},
            notes="CNN-LSTM trained by pipelines/06_train_deep.py",
            refresh_compare=False,
        )
        summary.cnn_card_json = rel(PATHS.artifacts_reports / f"model_card_{cnn_card.name}.json")

        ae_card = build_and_write(
            name=_AE_NAME,
            version=version,
            family="deep",
            metrics={
                "roc_auc": ae_metrics.roc_auc or 0.0,
                "pr_auc": ae_metrics.pr_auc or 0.0,
                "best_f1": ae_metrics.best_f1,
                "threshold": float(ae_metrics.threshold),
            },
            per_class={},
            confusion=[],
            latency={},
            trained_at=training_result.autoencoder.trained_at,
            training_config={
                "error_distribution": training_result.autoencoder.error_distribution,
            },
            notes="Benign autoencoder trained by pipelines/06_train_deep.py",
            refresh_compare=True,
        )
        summary.ae_card_json = rel(PATHS.artifacts_reports / f"model_card_{ae_card.name}.json")

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "deep training pipeline complete",
        extra={
            "version": summary.version,
            "cnn_macro_f1": summary.cnn_macro_f1,
            "ae_roc_auc": summary.ae_roc_auc,
            "promoted": summary.promoted,
            "elapsed": humanize(summary.elapsed_seconds),
        },
    )
    return summary


def _publish_dir(store: ModelStore,
                 family: str,
                 name: str,
                 version: str,
                 source: Path,
                 metrics: dict[str, float],
                 params: dict[str, Any]) -> None:
    """Publish ``source`` to the registry via a staging directory."""
    if not source.exists():
        raise CedaError(f"artifact directory not found: {rel(source)}")
    target = store.version_dir(family, name, version)
    if source.resolve() == target.resolve():
        if (source / "metadata.json").exists():
            raise RegistryError(
                f"refusing to overwrite registered version {family}/{name}/{version}"
            )
        with tempfile.TemporaryDirectory(
            prefix=f".staging_{name}_", dir=str(source.parent),
        ) as staging:
            staged_source = Path(staging) / "model"
            shutil.move(str(source), str(staged_source))
            try:
                store.publish(
                    family=family,
                    name=name,
                    version=version,
                    staging_dir=staged_source,
                    metrics=metrics,
                    params=params,
                    notes="pipelines/06_train_deep.py",
                )
            except Exception:
                if not source.exists() and staged_source.exists():
                    shutil.move(str(staged_source), str(source))
                raise
        return
    with tempfile.TemporaryDirectory(prefix=f".staging_{name}_") as staging:
        staging_path = Path(staging)
        for entry in source.rglob("*"):
            if not entry.is_file():
                continue
            relative = entry.relative_to(source)
            target = staging_path / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(entry, target)
        store.publish(
            family=family,
            name=name,
            version=version,
            staging_dir=staging_path,
            metrics=metrics,
            params=params,
            notes="pipelines/06_train_deep.py",
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train the CNN-LSTM classifier and benign autoencoder.",
    )
    parser.add_argument("--version", type=str, default=None,
                        help="Optional explicit semver; defaults to next minor.")
    parser.add_argument("--cnn-epochs", type=int, default=30,
                        help="Max CNN-LSTM epochs (default 30).")
    parser.add_argument("--ae-epochs", type=int, default=25,
                        help="Max autoencoder epochs (default 25).")
    parser.add_argument("--batch-size", type=int, default=512,
                        help="Batch size (default 512).")
    parser.add_argument("--val-size", type=float, default=0.2,
                        help="Internal validation fraction (default 0.2).")
    parser.add_argument("--max-rows", type=int, default=300_000,
                        help="Max training rows (default 300000).")
    parser.add_argument("--oversample", action="store_true",
                        help="Oversample minority classes in the CNN-LSTM train split.")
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
            version=args.version,
            cnn_epochs=args.cnn_epochs,
            ae_epochs=args.ae_epochs,
            batch_size=args.batch_size,
            val_size=args.val_size,
            max_rows=args.max_rows,
            oversample=args.oversample,
            seed=args.seed,
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("deep training failed")
        _write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] Deep training complete - v{summary.version}, "
        f"CNN macro-F1 {summary.cnn_macro_f1:.4f}, "
        f"AE ROC-AUC {summary.ae_roc_auc if summary.ae_roc_auc is not None else 'n/a'}, "
        f"{'promoted' if summary.promoted else 'not promoted'}"
    )
    print(f"  CNN: {summary.cnn_model_dir}")
    print(f"  AE:  {summary.ae_model_dir}")
    print(f"  eval:{summary.evaluation_report}")
    return 0


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = DeepTrainSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        finished_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        status="error",
        message=message,
        seed=int(args.seed or 1337),
        version=str(args.version or ""),
    )
    try:
        write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    sys.exit(main())