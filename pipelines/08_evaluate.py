# FILE: pipelines/08_evaluate.py
"""Evaluation / report pipeline — 08/09.

Aggregates model cards across all model families (NLP, deep, ANN) into
the final artifacts:

* **Compare report** — ``artifacts/reports/compare.html`` refreshed from
  every model card.
* **Model Lab data** — a single ``artifacts/reports/model_summary.json``
  with per-model metrics, latency, and best-per-metric pointers that the
  dashboard's *Model Lab* page (07) reads on startup.
* **Optional PDF** — a one-click PDF report via
  :func:`src.eval.pdf_report.generate_report` including EDA figures,
  model cards, and a sample of hybrid verdicts drawn from the
  validation split.

CLI:

    python pipelines/08_evaluate.py
    python pipelines/08_evaluate.py --no-pdf --sample-verdicts 10

Exits non-zero on any failure. Summary is written to
``artifacts/logs/pipeline_08_evaluate.json``.

Synopsis objective served: §4.10 eval (report cards, comparison, PDF);
dashboard page 07.

Side effects: writes ``compare.html``, ``model_summary.json``, optionally
``report.pdf``, and the run summary.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.eval.compare import compare_by_name, format_comparison_markdown
from src.eval.pdf_report import generate_report
from src.eval.report_card import (
    list_model_cards,
    write_compare_html,
    write_text,
)
from src.features.registry import load_active_features
from src.hybrid.anomaly import NullScorer, score_anomalies
from src.hybrid.fusion import fuse_batch
from src.hybrid.rules import default_or_load
from src.nlp.train import load_model as load_nlp_model, score_frame as score_nlp
from src.utils.io import read_parquet, write_json
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, FeatureError, ModelError

_LOG = get_logger("pipelines.08_evaluate")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_08_evaluate.json"
MODEL_SUMMARY_PATH: Path = PATHS.artifacts_reports / "model_summary.json"
VAL_PATH: Path = PATHS.data_processed / "val.parquet"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class EvaluateSummary:
    """Summary of the evaluation pipeline."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    n_models: int = 0
    best_per_metric: dict[str, str] = field(default_factory=dict)
    compare_html: str = ""
    model_summary: str = ""
    pdf_path: str = ""
    n_sample_verdicts: int = 0
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "n_models": self.n_models,
            "best_per_metric": dict(self.best_per_metric),
            "compare_html": self.compare_html,
            "model_summary": self.model_summary,
            "pdf_path": self.pdf_path,
            "n_sample_verdicts": self.n_sample_verdicts,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_evaluate(sample_verdicts: int = 8,
                 build_pdf: bool = True,
                 seed: int | None = None) -> EvaluateSummary:
    """Run the evaluation/report pipeline end-to-end."""
    summary = EvaluateSummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    set_global_seed(seed)

    with Timer("pipeline.08_evaluate") as total_t:
        names = list_model_cards()
        if not names:
            raise CedaError(
                "no model cards found; run pipelines/05, 06, 07 first"
            )
        try:
            comparison = compare_by_name(names)
        except ModelError as exc:
            raise CedaError(f"model comparison failed: {exc}") from exc
        summary.n_models = len(comparison.models)
        summary.best_per_metric = dict(comparison.best_per_metric)

        summary_payload = {
            "generated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            "n_models": summary.n_models,
            "models": comparison.models,
            "best_per_metric": dict(comparison.best_per_metric),
            "metrics": comparison.metrics_frame.reset_index().to_dict(orient="records"),
            "latency": comparison.latency_frame.reset_index().to_dict(orient="records"),
            "per_class_f1": comparison.per_class_f1.reset_index().to_dict(orient="records"),
        }
        write_json(summary_payload, MODEL_SUMMARY_PATH, indent=2)
        summary.model_summary = rel(MODEL_SUMMARY_PATH)

        try:
            compare_path = write_compare_html(names)
        except Exception as exc:  # noqa: BLE001
            raise CedaError(f"compare.html generation failed: {exc}") from exc
        summary.compare_html = rel(compare_path)

        try:
            write_text(
                format_comparison_markdown(comparison),
                PATHS.artifacts_reports / "compare.md",
            )
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("compare.md write failed", extra={"error": str(exc)})

        if build_pdf:
            verdicts = _collect_sample_verdicts(sample_verdicts, seed=seed) if sample_verdicts else []
            summary.n_sample_verdicts = len(verdicts)
            try:
                pdf_path = generate_report(sample_verdicts=verdicts)
            except ModelError as exc:
                _LOG.warning("PDF generation skipped", extra={"error": str(exc)})
                pdf_path = None
            if pdf_path is not None:
                summary.pdf_path = rel(pdf_path)

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "evaluate pipeline complete",
        extra={
            "n_models": summary.n_models,
            "pdf": summary.pdf_path,
            "elapsed": humanize(summary.elapsed_seconds),
        },
    )
    return summary


# --------------------------------------------------------------------------- #
# Hybrid sample verdicts
# --------------------------------------------------------------------------- #
def _collect_sample_verdicts(count: int, seed: int) -> list[dict[str, Any]]:
    """Score a small sample of validation rows with the hybrid engine."""
    if count <= 0:
        return []
    if not VAL_PATH.exists():
        _LOG.warning("validation frame not found", extra={"path": rel(VAL_PATH)})
        return []
    try:
        feature_list = load_active_features()
    except FeatureError as exc:
        _LOG.warning("feature set unavailable", extra={"error": str(exc)})
        return []
    try:
        val_df = read_parquet(VAL_PATH)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading validation frame", extra={"error": str(exc)})
        return []
    if val_df.empty or not set(feature_list).issubset(val_df.columns):
        return []
    sample = val_df.sample(n=min(count, len(val_df)), random_state=seed).reset_index(drop=True)

    try:
        nlp = load_nlp_model()
    except ModelError as exc:
        _LOG.warning("NLP model unavailable", extra={"error": str(exc)})
        return []

    try:
        scored = score_nlp(nlp, sample)
    except ModelError as exc:
        _LOG.warning("NLP scoring failed", extra={"error": str(exc)})
        return []

    proba = scored[[f"proba_{cls}" for cls in nlp.classifier.classes]].to_numpy()
    ruleset = default_or_load()
    rule_hits = ruleset.evaluate(sample)
    anomaly = score_anomalies(NullScorer(), sample, feature_list)
    try:
        batch = fuse_batch(
            df=sample,
            rule_hits=[
                {
                    "rule_id": hit.rule_id,
                    "family": hit.family,
                    "severity": hit.severity,
                    "mask": hit.mask.to_numpy(),
                }
                for hit in rule_hits
            ],
            anomaly_scores=anomaly.scores,
            probabilities=proba,
            predicted_labels=scored["label_pred"].astype(str).tolist(),
            predicted_families=scored["family_pred"].astype(str).tolist(),
        )
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("hybrid fusion failed", extra={"error": str(exc)})
        return []

    try:
        from src.explain.narrative import build_narratives

        narratives = build_narratives(batch.verdicts)
    except Exception:  # noqa: BLE001
        narratives = []

    out: list[dict[str, Any]] = []
    for i, verdict in enumerate(batch.verdicts):
        payload = verdict.as_dict()
        if i < len(narratives):
            payload["narrative"] = narratives[i].as_dict()
        out.append(payload)
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate model cards into reports and (optionally) build the PDF.",
    )
    parser.add_argument("--sample-verdicts", type=int, default=8,
                        help="Number of sample hybrid verdicts to embed in the PDF (default 8).")
    parser.add_argument("--no-pdf", action="store_true",
                        help="Skip the PDF report.")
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
        summary = run_evaluate(
            sample_verdicts=int(args.sample_verdicts),
            build_pdf=not args.no_pdf,
            seed=args.seed,
        )
    except CedaError as exc:
        _LOG.exception("evaluate failed", extra={"error": str(exc)})
        _write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected evaluate failure")
        _write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] Evaluate complete - {summary.n_models} model card(s), "
        f"{summary.n_sample_verdicts} sample verdict(s)"
    )
    print(f"  compare: {summary.compare_html}")
    print(f"  summary: {summary.model_summary}")
    if summary.pdf_path:
        print(f"  pdf:     {summary.pdf_path}")
    return 0


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = EvaluateSummary(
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