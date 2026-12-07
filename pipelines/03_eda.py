# FILE: pipelines/03_eda.py
"""EDA pipeline — 03/09.

Runs the full EDA suite over the cleaned training data and the sampled
raw data:

1. **Load** ``data/processed/train.parquet`` (produced by
   ``pipelines/02_clean.py``).
2. **Load** one sampled raw Parquet **with** the ``timestamp`` column so
   the temporal module has data to plot.
3. **Compute mutual-information scores** on the cleaned frame so scatter
   pairs in the bivariate module pick the strongest features.
4. **Run** the EDA gallery (univariate, bivariate, multivariate,
   signatures, sankey) on the cleaned frame.
5. **Run** the temporal module on the sampled raw frame.
6. **Write** ``artifacts/figures/gallery.json`` and ``gallery.md`` plus a
   pipeline summary.

CLI:

    python pipelines/03_eda.py
    python pipelines/03_eda.py --max-univariate 8 --max-features 40

Exits non-zero on any failure.

Synopsis objective served: §4.3 EDA (all figures, one pass); dashboard
pages 03/04/05/06.

Side effects: writes every figure file plus the gallery index and the
run summary.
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
from src.eda.bivariate import run_bivariate
from src.eda.gallery import GALLERY_JSON
from src.eda.multivariate import run_multivariate
from src.eda.sankey import run_sankey
from src.eda.signatures import run_signatures
from src.eda.temporal import run_temporal
from src.eda.univariate import FigureRecord, run_univariate
from src.features.mutual_info import compute_mutual_info
from src.ingest.manifest import load_manifest
from src.utils.io import read_parquet, write_json, write_text
from src.utils.logger import configure_root, get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer, humanize
from src.utils.validate import CedaError, FeatureError

_LOG = get_logger("pipelines.03_eda")
SUMMARY_PATH: Path = PATHS.artifacts_logs / "pipeline_03_eda.json"
TRAIN_PATH: Path = PATHS.data_processed / "train.parquet"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class EDASummary:
    """Summary of an EDA run."""

    started_at: str = ""
    finished_at: str = ""
    status: str = "ok"
    message: str = ""
    seed: int = 1337
    n_rows_cleaned: int = 0
    n_rows_temporal: int = 0
    n_figures: int = 0
    stage_counts: dict[str, int] = field(default_factory=dict)
    gallery_path: str = ""
    elapsed_seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "status": self.status,
            "message": self.message,
            "seed": self.seed,
            "n_rows_cleaned": self.n_rows_cleaned,
            "n_rows_temporal": self.n_rows_temporal,
            "n_figures": self.n_figures,
            "stage_counts": dict(self.stage_counts),
            "gallery_path": self.gallery_path,
            "elapsed_seconds": self.elapsed_seconds,
        }


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def _load_cleaned() -> pd.DataFrame:
    """Load the cleaned training frame.

    Returns:
        The DataFrame.

    Raises:
        CedaError: If the file is missing.
    """
    if not TRAIN_PATH.exists():
        raise CedaError(
            f"cleaned training frame not found: {rel(TRAIN_PATH)}; "
            "run pipelines/02_clean.py first"
        )
    return read_parquet(TRAIN_PATH)


def _load_temporal_frame() -> pd.DataFrame | None:
    """Load one sampled raw Parquet that still has ``timestamp``.

    Returns:
        Concatenated DataFrame of sample Parquets with a ``timestamp``
        column, or ``None`` if none exist.
    """
    try:
        manifest = load_manifest()
    except Exception as exc:  # noqa: BLE001
        raise CedaError("sample manifest unreadable") from exc
    paths: list[Path] = []
    for entry in manifest.get("files", []) or []:
        if not isinstance(entry, dict):
            continue
        sample = entry.get("sample_path")
        if not sample:
            continue
        path = PATHS.repo_root / sample
        if path.exists():
            paths.append(path)
    if not paths:
        return None
    frames: list[pd.DataFrame] = []
    for path in paths:
        try:
            frame = read_parquet(path)
        except Exception:  # noqa: BLE001
            continue
        if "timestamp" in frame.columns:
            frames.append(frame)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run_eda(max_univariate: int = 6,
            max_features: int = 40,
            seed: int | None = None) -> EDASummary:
    """Run the EDA suite end-to-end."""
    summary = EDASummary(
        started_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
    )
    from src.utils.io import load_config

    cfg = load_config()
    if seed is None:
        seed = int((cfg.get("seed", {}) or {}).get("random_state", 1337))
    summary.seed = int(seed)
    set_global_seed(seed)

    with Timer("pipeline.03_eda") as total_t:
        cleaned = _load_cleaned()
        summary.n_rows_cleaned = int(len(cleaned))
        _LOG.info("cleaned frame loaded", extra={"rows": summary.n_rows_cleaned})

        mi_scores: dict[str, float] = {}
        try:
            mi_ranking = compute_mutual_info(
                cleaned, target="label", random_state=seed, max_rows=100_000,
            )
            mi_scores = {str(k): float(v) for k, v in mi_ranking.scores.items()}
        except FeatureError as exc:
            _LOG.warning("mutual info skipped", extra={"error": str(exc)})

        records: list[FigureRecord] = []

        try:
            univariate_records = run_univariate(cleaned, max_features=max_univariate)
            records.extend(univariate_records)
            summary.stage_counts["univariate"] = len(univariate_records)
        except FeatureError as exc:
            _LOG.warning("univariate stage skipped", extra={"error": str(exc)})

        try:
            bivariate_records = run_bivariate(cleaned, mi_scores=mi_scores)
            records.extend(bivariate_records)
            summary.stage_counts["bivariate"] = len(bivariate_records)
        except FeatureError as exc:
            _LOG.warning("bivariate stage skipped", extra={"error": str(exc)})

        try:
            multivariate_records = run_multivariate(cleaned, max_features=max_features)
            records.extend(multivariate_records)
            summary.stage_counts["multivariate"] = len(multivariate_records)
        except FeatureError as exc:
            _LOG.warning("multivariate stage skipped", extra={"error": str(exc)})

        try:
            signature_records = run_signatures(cleaned)
            records.extend(signature_records)
            summary.stage_counts["signatures"] = len(signature_records)
        except FeatureError as exc:
            _LOG.warning("signature stage skipped", extra={"error": str(exc)})

        try:
            sankey_records = run_sankey(cleaned)
            records.extend(sankey_records)
            summary.stage_counts["sankey"] = len(sankey_records)
        except FeatureError as exc:
            _LOG.warning("sankey stage skipped", extra={"error": str(exc)})

        temporal = _load_temporal_frame()
        if temporal is not None:
            summary.n_rows_temporal = int(len(temporal))
            try:
                temporal_records = run_temporal(temporal)
                records.extend(temporal_records)
                summary.stage_counts["temporal"] = len(temporal_records)
            except FeatureError as exc:
                _LOG.warning("temporal stage skipped", extra={"error": str(exc)})
        else:
            _LOG.warning(
                "temporal EDA skipped: no sample retains the timestamp column",
            )

        summary.n_figures = len(records)
        _write_gallery_index(records, n_rows=summary.n_rows_cleaned)
        summary.gallery_path = rel(GALLERY_JSON)

    summary.finished_at = _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    summary.elapsed_seconds = float(total_t.elapsed or 0.0)
    write_json(summary.as_dict(), SUMMARY_PATH, indent=2)
    _LOG.info(
        "EDA pipeline complete",
        extra={
            "figures": summary.n_figures,
            "elapsed": humanize(summary.elapsed_seconds),
            "summary": rel(SUMMARY_PATH),
        },
    )
    return summary


def _write_gallery_index(records: list[FigureRecord], n_rows: int) -> None:
    """Write the aggregated gallery index (JSON + Markdown).

    Args:
        records: All figures produced by this run.
        n_rows: Number of cleaned rows analysed.

    Side effects:
        Writes ``artifacts/figures/gallery.json`` and
        ``artifacts/figures/gallery.md``.
    """
    payload = {
        "generated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "n_figures": len(records),
        "n_rows": int(n_rows),
        "figures": [r.as_dict() for r in records],
    }
    write_json(payload, GALLERY_JSON, indent=2)
    lines: list[str] = []
    lines.append("# EDA Figure Gallery")
    lines.append("")
    lines.append(f"_Generated: {payload['generated_at']}_")
    lines.append(f"_Figures: {payload['n_figures']} · Rows analysed: {payload['n_rows']:,}_")
    lines.append("")
    lines.append("| # | Figure | Objective | PNG | HTML | Explainer key |")
    lines.append("|---|---|---|---|---|---|")
    for i, fig in enumerate(payload["figures"], start=1):
        title = str(fig.get("title", "")).replace("|", "\\|")
        objective = str(fig.get("objective", "")).replace("|", "\\|")
        lines.append(
            "| {i} | {title} | {objective} | [{png}]({png}) | [{html}]({html}) | `{key}` |".format(
                i=i,
                title=title,
                objective=objective,
                png=fig.get("png_path", ""),
                html=fig.get("html_path", ""),
                key=fig.get("explainer_key", ""),
            )
        )
    lines.append("")
    write_text("\n".join(lines), PATHS.artifacts_figures / "gallery.md")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the full EDA suite and populate the figure gallery.",
    )
    parser.add_argument("--max-univariate", type=int, default=6,
                        help="Max features rendered in the univariate panels (default 6).")
    parser.add_argument("--max-features", type=int, default=40,
                        help="Max features rendered in the multivariate heatmap (default 40).")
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
        summary = run_eda(
            max_univariate=args.max_univariate,
            max_features=args.max_features,
            seed=args.seed,
        )
    except (CedaError, FeatureError) as exc:
        _LOG.exception("eda failed", extra={"error": str(exc)})
        _write_error_summary(args, str(exc))
        return 1
    except Exception as exc:  # noqa: BLE001
        _LOG.exception("unexpected EDA failure")
        _write_error_summary(args, str(exc))
        return 1
    print(
        f"[OK] EDA complete - {summary.n_figures} figures across "
        f"{len(summary.stage_counts)} stage(s), "
        f"{summary.elapsed_seconds:.1f}s"
    )
    print(f"  gallery: {summary.gallery_path}")
    return 0


def _write_error_summary(args: argparse.Namespace, message: str) -> None:
    summary = EDASummary(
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