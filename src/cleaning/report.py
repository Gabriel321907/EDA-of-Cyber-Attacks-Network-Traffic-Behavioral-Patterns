# FILE: src/cleaning/report.py
"""Cleaning-report persistence for CybersecurityEDA.

Consumes the :class:`src.cleaning.cleaner.CleanReport` produced when the
cleaner is fitted and writes it as both JSON (machine-readable, consumed by
the dashboard's *Ingest & Data Quality* page) and Markdown (human-readable,
embedded verbatim in ``docs/REPORT_TEMPLATE.md``).

Synopsis objective served: §4.2 cleaning — auditable record of every
transform applied (dropped columns, impute counts, outlier flags, class
caps).

Side effects: writes ``artifacts/reports/cleaning_report.json`` and
``artifacts/reports/cleaning_report.md``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from config.paths import PATHS, rel
from src.cleaning.cleaner import CleanReport
from src.utils.io import write_json, write_text
from src.utils.logger import get_logger
from src.utils.validate import IoError as ProjectIoError

_LOG = get_logger("cleaning.report")

_JSON_PATH: Path = PATHS.artifacts_reports / "cleaning_report.json"
_MD_PATH: Path = PATHS.artifacts_reports / "cleaning_report.md"


# --------------------------------------------------------------------------- #
# JSON
# --------------------------------------------------------------------------- #
def write_cleaning_report(report: CleanReport) -> dict[str, Path]:
    """Persist the cleaning report as JSON and Markdown.

    Args:
        report: The :class:`CleanReport` emitted by a fitted cleaner.

    Returns:
        Mapping with ``json`` and ``markdown`` destination paths.

    Side effects:
        Writes the two artifacts under ``artifacts/reports/``.
    """
    payload = _to_payload(report)
    write_json(payload, _JSON_PATH, indent=2, sort_keys=False)
    write_text(_to_markdown(report), _MD_PATH)
    _LOG.info(
        "cleaning report written",
        extra={
            "json": rel(_JSON_PATH),
            "markdown": rel(_MD_PATH),
            "rows_in": report.rows_in,
            "rows_out": report.rows_out,
        },
    )
    return {"json": _JSON_PATH, "markdown": _MD_PATH}


def load_cleaning_report() -> dict[str, Any]:
    """Read the persisted cleaning report JSON.

    Returns:
        Parsed report dict.

    Raises:
        ProjectIoError: If the report is missing or malformed.
    """
    from src.utils.io import read_json

    if not _JSON_PATH.exists():
        raise ProjectIoError(f"cleaning report missing: {rel(_JSON_PATH)}")
    return read_json(_JSON_PATH)


# --------------------------------------------------------------------------- #
# Serialisation
# --------------------------------------------------------------------------- #
def _to_payload(report: CleanReport) -> dict[str, Any]:
    """Convert ``report`` to a stable JSON payload.

    Args:
        report: The cleaning report.

    Returns:
        Dict with a stable key order and a ``schema_version`` field so
        future changes can be detected by consumers.
    """
    payload = report.as_dict()
    payload["schema_version"] = 1
    payload["generated_by"] = "src.cleaning.report"
    return payload


def _to_markdown(report: CleanReport) -> str:
    """Render the cleaning report as a Markdown document.

    Args:
        report: The cleaning report.

    Returns:
        Markdown string with summary tables and per-step details.
    """
    lines: list[str] = []
    lines.append("# Cleaning Report")
    lines.append("")
    lines.append(f"_Generated: {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z_")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| Rows in | {report.rows_in:,} |")
    lines.append(f"| Rows out | {report.rows_out:,} |")
    lines.append(f"| Rows dropped by class cap | {report.rows_subsampled_dropped:,} |")
    lines.append(f"| Features retained | {len(report.feature_columns)} |")
    lines.append(f"| Scaler | {report.scaler_kind} |")
    lines.append(f"| Generated at | {report.generated_at} |")
    lines.append("")

    lines.append("## Step 1 — Non-feature columns dropped")
    lines.append("")
    if report.dropped_columns:
        for column in report.dropped_columns:
            lines.append(f"- `{column}`")
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Step 2 — ±Infinity replacement")
    lines.append("")
    if report.inf_replaced:
        lines.append("| Feature | ±Inf values replaced |")
        lines.append("|---|---|")
        for column, count in sorted(report.inf_replaced.items(), key=lambda kv: -kv[1]):
            lines.append(f"| `{column}` | {count:,} |")
    else:
        lines.append("_No ±Infinity values found._")
    lines.append("")

    lines.append("## Step 3 — Median imputation (per family)")
    lines.append("")
    if report.nan_counts_before:
        total_nan = sum(report.nan_counts_before.values())
        lines.append(f"Total NaN cells before imputation: **{total_nan:,}**")
        lines.append("")
        top = sorted(report.nan_counts_before.items(), key=lambda kv: -kv[1])[:20]
        lines.append("| Feature | NaN count (before imputation) |")
        lines.append("|---|---|")
        for column, count in top:
            lines.append(f"| `{column}` | {count:,} |")
        if len(report.nan_counts_before) > 20:
            lines.append(
                f"| _… {len(report.nan_counts_before) - 20} more features_ | |"
            )
    else:
        lines.append("_No NaN values found._")
    lines.append("")

    lines.append("## Step 4 — Constant / near-constant columns dropped")
    lines.append("")
    if report.dropped_constant_columns:
        for column in report.dropped_constant_columns:
            lines.append(f"- `{column}`")
    else:
        lines.append("_None._")
    lines.append("")

    lines.append("## Step 5 — Outlier flags")
    lines.append("")
    outliers = report.outlier_report or {}
    lines.append(f"- IQR-flagged rows (any feature): **{outliers.get('n_flagged_iqr', 0):,}**")
    lines.append(f"- Isolation-Forest-flagged rows: **{outliers.get('n_flagged_iforest', 0):,}**")
    lines.append("")
    lines.append(
        "_Outlier flags are added as extra columns and never delete rows — "
        "the hybrid rule engine consumes them downstream._"
    )
    lines.append("")

    lines.append("## Step 6 — StandardScaler")
    lines.append("")
    lines.append(
        "Fit on the training split only. Features scaled to zero mean / "
        "unit variance. The scaler is persisted with the cleaner bundle for "
        "reuse at inference time."
    )
    lines.append("")

    lines.append("## Step 7 — Stratified class cap")
    lines.append("")
    lines.append(f"Cap per canonical label: **≤ {report.rows_subsampled_dropped + report.rows_out and 'see family table'}** rows")
    lines.append("")
    lines.append("| Family | Rows before | Rows after |")
    lines.append("|---|---|---|")
    families = sorted(
        set(report.family_counts_in) | set(report.family_counts_out)
    )
    for family in families:
        before = report.family_counts_in.get(family, 0)
        after = report.family_counts_out.get(family, 0)
        lines.append(f"| `{family}` | {before:,} | {after:,} |")
    lines.append("")

    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- SMOTE is **not** applied here. It is available opt-in via "
        "`src.cleaning.cleaner.apply_smote`; applying it to the full "
        "16M-row corpus is infeasible (documented in DECISIONS.md)."
    )
    lines.append(
        "- Outlier flags are isloated from the feature matrix; the classifier "
        "and neural stages consume only the cleaned numeric features."
    )
    lines.append("")
    return "\n".join(lines)