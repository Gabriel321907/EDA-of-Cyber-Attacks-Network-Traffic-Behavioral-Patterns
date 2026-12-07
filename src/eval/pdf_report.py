# FILE: src/eval/pdf_report.py
"""One-click PDF report generation.

Produces ``artifacts/reports/report.pdf`` — a single, self-contained PDF
combining:

1. Cover page with project title, generation timestamp, git commit,
   dataset-manifest SHA, and figure count.
2. **Data section** — manifest summary (rows, families, files) and the
   ingest audit summary table.
3. **EDA section** — every PNG figure from ``artifacts/figures/gallery.json``
   (in gallery order) with its caption pulled from the chart-explanation
   registry (:mod:`dashboard.components.explainers`) and the synopsis
   objective.
4. **Model section** — model cards (one page per model) with aggregate
   metrics, per-class table, latency, intended use, known failure modes
   and mitigations.
5. **Sample verdicts** — a small table of example predictions with the
   packet labels and the narrative explanation.
6. **Footer** — reproducibility hash and contact.

The module is separated from :mod:`src.eval.report_card` so that PDF
generation can be swapped or disabled without touching the model-card
code (ADR-003).

The report is built with :mod:`reportlab` which is pure-Python and pip
installable, so it runs on CPU-only machines without system dependencies.

Synopsis objective served: §9 "one-click PDF report (EDA findings + model
card + sample verdicts)".

Side effects: writes ``artifacts/reports/report.pdf`` and any temporary
assets under ``artifacts/reports/_pdf_tmp/`` (cleaned up on success).
"""

from __future__ import annotations

import datetime as _dt
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from config.paths import PATHS, rel
from src.utils.hash import hash_git_state, sha256_file
from src.utils.io import read_json
from src.utils.logger import get_logger
from src.utils.validate import ModelError
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph

_LOG = get_logger("eval.pdf_report")

OUTPUT_PATH: Path = PATHS.artifacts_reports / "report.pdf"
TMP_DIR: Path = PATHS.artifacts_reports / "_pdf_tmp"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ReportInputs:
    """Inputs collected before rendering.

    Attributes:
        title: Report title.
        subtitle: Optional subtitle.
        manifest: Parsed ``data/samples/manifest.json`` (or empty).
        audit: Parsed ``artifacts/ingest_audit.json`` (or empty).
        gallery: Parsed ``artifacts/figures/gallery.json`` (or empty).
        model_cards: List of parsed model cards.
        sample_verdicts: List of sample-verdict dicts (optional).
        chart_explanations: Mapping ``explainer_key -> explanation dict``.
        git: Git-state dict.
        manifest_sha: SHA-256 of the sample manifest.
        generated_at: ISO-8601 timestamp.
    """

    title: str = "Exploratory Data Analysis of Cyber Attacks, Network Traffic & Behavioral Patterns"
    subtitle: str = "Capstone Report"
    manifest: dict[str, Any] = field(default_factory=dict)
    audit: dict[str, Any] = field(default_factory=dict)
    gallery: dict[str, Any] = field(default_factory=dict)
    model_cards: list[dict[str, Any]] = field(default_factory=list)
    sample_verdicts: list[dict[str, Any]] = field(default_factory=list)
    chart_explanations: dict[str, dict[str, Any]] = field(default_factory=dict)
    git: dict[str, Any] = field(default_factory=dict)
    manifest_sha: str = ""
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )


# --------------------------------------------------------------------------- #
# Input collection
# --------------------------------------------------------------------------- #
def _load_json_if_exists(path: Path) -> dict[str, Any]:
    """Return the parsed JSON at ``path`` or an empty dict.

    Args:
        path: Absolute path.

    Returns:
        Parsed payload (``{}`` on any failure).
    """
    if not path.exists():
        return {}
    try:
        return read_json(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed loading JSON", extra={"path": rel(path), "error": str(exc)})
        return {}


def _load_chart_explanations() -> dict[str, dict[str, Any]]:
    """Return the chart-explanation registry as a mapping.

    The registry lives in :mod:`dashboard.components.explainers`. We
    import it lazily so this module does not force the dashboard package
    to be on the import path for pure-model tests.

    Returns:
        Mapping ``explainer_key -> explanation dict``. Empty if the
        registry cannot be imported.
    """
    try:
        from dashboard.components.explainers import EXPLAINERS  # type: ignore[import-not-found]
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(EXPLAINERS, Mapping):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for key, entry in EXPLAINERS.items():
        if hasattr(entry, "as_dict"):
            try:
                out[str(key)] = entry.as_dict()  # type: ignore[union-attr]
            except Exception:  # noqa: BLE001
                continue
        elif isinstance(entry, Mapping):
            out[str(key)] = dict(entry)
    return out


def collect_inputs(sample_verdicts: Sequence[Mapping[str, Any]] | None = None) -> ReportInputs:
    """Gather every input required by :func:`render_report`.

    Args:
        sample_verdicts: Optional sample-verdict list to include in the
            PDF. If omitted, the report omits the sample-verdicts section.

    Returns:
        A populated :class:`ReportInputs`.
    """
    manifest = _load_json_if_exists(PATHS.sample_manifest)
    audit = _load_json_if_exists(PATHS.artifacts / "ingest_audit.json")
    gallery = _load_json_if_exists(PATHS.artifacts_figures / "gallery.json")

    cards: list[dict[str, Any]] = []
    reports_dir = PATHS.artifacts_reports
    if reports_dir.exists():
        for card_path in sorted(reports_dir.glob("model_card_*.json")):
            payload = _load_json_if_exists(card_path)
            if payload:
                cards.append(payload)

    manifest_sha = ""
    if PATHS.sample_manifest.exists():
        try:
            manifest_sha = sha256_file(PATHS.sample_manifest)
        except Exception:  # noqa: BLE001
            manifest_sha = ""

    return ReportInputs(
        manifest=manifest,
        audit=audit,
        gallery=gallery,
        model_cards=cards,
        sample_verdicts=list(sample_verdicts or []),
        chart_explanations=_load_chart_explanations(),
        git=hash_git_state(PATHS.repo_root),
        manifest_sha=manifest_sha,
    )


# --------------------------------------------------------------------------- #
# Renderer
# --------------------------------------------------------------------------- #
def render_report(inputs: ReportInputs, output_path: Path | None = None) -> Path:
    """Render the PDF report and return the destination path.

    Args:
        inputs: The collected :class:`ReportInputs`.
        output_path: Optional destination path. Defaults to
            :data:`OUTPUT_PATH`.

    Returns:
        The destination path.

    Raises:
        ModelError: If ``reportlab`` is unavailable or rendering fails.

    Side effects:
        Writes ``output_path``. Temporary images are stored in
        :data:`TMP_DIR` and removed on success.
    """
    try:
        from reportlab.lib import colors  # type: ignore[import-not-found]
        from reportlab.lib.pagesizes import A4  # type: ignore[import-not-found]
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # type: ignore[import-not-found]
        from reportlab.lib.units import cm  # type: ignore[import-not-found]
        from reportlab.platypus import (  # type: ignore[import-not-found]
            Image,
            PageBreak,
            Paragraph,
            SimpleDocTemplate,
            Spacer,
            Table,
            TableStyle,
        )
    except ImportError as exc:  # pragma: no cover
        raise ModelError(
            "reportlab is required for the PDF report; install reportlab>=4.0"
        ) from exc

    destination = output_path or OUTPUT_PATH
    destination.parent.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    styles = getSampleStyleSheet()
    style_h1 = ParagraphStyle(
        "CedaH1", parent=styles["Heading1"],
        fontName="Helvetica-Bold", fontSize=18, leading=22,
        spaceAfter=10, textColor=colors.HexColor("#0B1016"),
    )
    style_h2 = ParagraphStyle(
        "CedaH2", parent=styles["Heading2"],
        fontName="Helvetica-Bold", fontSize=13, leading=17,
        spaceAfter=6, textColor=colors.HexColor("#1F3B4F"),
    )
    style_body = ParagraphStyle(
        "CedaBody", parent=styles["BodyText"],
        fontName="Helvetica", fontSize=10, leading=13,
    )
    style_caption = ParagraphStyle(
        "CedaCaption", parent=styles["Italic"],
        fontName="Helvetica-Oblique", fontSize=9, leading=11,
        textColor=colors.HexColor("#3B4D5C"), spaceBefore=2, spaceAfter=8,
    )
    style_code = ParagraphStyle(
        "CedaCode", parent=styles["Code"],
        fontName="Courier", fontSize=8, leading=10,
    )

    story: list[Any] = []

    # --- Cover page ----------------------------------------------------- #
    story.append(Spacer(1, 4 * cm))
    story.append(Paragraph(inputs.title, style_h1))
    story.append(Paragraph(inputs.subtitle, style_h2))
    story.append(Spacer(1, 0.5 * cm))
    cover_rows = [
        ["Generated", inputs.generated_at],
        ["Git commit", inputs.git.get("commit") or "(not available)"],
        ["Git branch", inputs.git.get("branch") or "(not available)"],
        ["Manifest SHA-256", inputs.manifest_sha or "(not available)"],
        ["Figures", str(len((inputs.gallery.get("figures") or [])))],
        ["Model cards", str(len(inputs.model_cards))],
    ]
    cover_table = Table(cover_rows, colWidths=[4 * cm, 12 * cm])
    cover_table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2F6")),
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(cover_table)
    story.append(PageBreak())

    # --- Data section --------------------------------------------------- #
    story.append(Paragraph("1. Data", style_h1))
    story.append(_manifest_section(inputs.manifest, styles, Table, TableStyle, Paragraph, colors))
    story.append(Spacer(1, 0.3 * cm))
    story.append(_audit_section(inputs.audit, styles, Table, TableStyle, Paragraph, colors))
    story.append(PageBreak())

    # --- EDA section ---------------------------------------------------- #
    story.append(Paragraph("2. Exploratory Data Analysis", style_h1))
    story.append(Paragraph(
        "Every figure generated by pipelines/03_eda.py is embedded below "
        "in gallery order, with the explanation that accompanies it on the "
        "dashboard.",
        style_body,
    ))
    story.append(Spacer(1, 0.3 * cm))
    figures = inputs.gallery.get("figures") or []
    if not figures:
        story.append(Paragraph(
            "<i>No EDA figures found. Run `python pipelines/03_eda.py` "
            "before generating the PDF report.</i>", style_body,
        ))
    else:
        for i, figure in enumerate(figures, start=1):
            story.extend(_figure_block(
                figure, inputs.chart_explanations, i,
                styles, Image, Paragraph, style_caption, Spacer, TMP_DIR,
            ))
    story.append(PageBreak())

    # --- Model section -------------------------------------------------- #
    story.append(Paragraph("3. Models", style_h1))
    if not inputs.model_cards:
        story.append(Paragraph(
            "<i>No model cards found. Run `python pipelines/08_evaluate.py` "
            "to generate model cards.</i>", style_body,
        ))
    else:
        for card in inputs.model_cards:
            story.extend(_model_card_block(
                card, styles, Table, TableStyle, Paragraph, colors, Spacer,
            ))
            story.append(PageBreak())

    # --- Sample verdicts section --------------------------------------- #
    if inputs.sample_verdicts:
        story.append(Paragraph("4. Sample verdicts", style_h1))
        story.extend(_sample_verdicts_block(
            inputs.sample_verdicts, styles, Table, TableStyle, Paragraph,
            colors, style_code,
        ))
        story.append(PageBreak())

    # --- Footer --------------------------------------------------------- #
    story.append(Paragraph("Reproducibility", style_h2))
    story.append(Paragraph(
        f"Report generated on {inputs.generated_at} from repository commit "
        f"`{inputs.git.get('commit') or 'unknown'}`. "
        f"The sample manifest SHA-256 is <font name='Courier'>{inputs.manifest_sha}</font>. "
        "Regenerate by running `python src/eval/pdf_report.py`.",
        style_body,
    ))

    doc = SimpleDocTemplate(
        str(destination),
        pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.6 * cm, bottomMargin=1.6 * cm,
        title=inputs.title,
        author="CybersecurityEDA",
    )
    try:
        doc.build(story)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed building PDF report: {exc}") from exc
    # Clean up temporary assets.
    try:
        shutil.rmtree(TMP_DIR, ignore_errors=True)
    except OSError:
        pass

    _LOG.info("pdf report written", extra={"path": rel(destination)})
    return destination


# --------------------------------------------------------------------------- #
# Block renderers
# --------------------------------------------------------------------------- #
def _manifest_section(manifest: Mapping[str, Any], styles,
                      Table, TableStyle, Paragraph, colors) -> Any:
    """Return the manifest summary block."""
    if not manifest:
        return Paragraph(
            "<i>No sample manifest found (data/samples/manifest.json).</i>",
            styles["BodyText"],
        )
    totals = manifest.get("totals", {}) or {}
    files = manifest.get("files", []) or []
    header = Paragraph("Manifest summary", styles["Heading2"])
    rows = [
        ["Files ingested", str(len(files))],
        ["Total rows", f"{int(totals.get('rows_total', 0)):,}"],
        ["Sampled rows", f"{int(totals.get('rows_kept', 0)):,}"],
        ["Rejected rows", f"{int(totals.get('rows_rejected', 0)):,}"],
        ["Random seed", str(manifest.get("seed", ""))],
        ["Per-file cap", str(manifest.get("per_file_cap", ""))],
    ]
    table = Table(rows, colWidths=[5 * cm, 11 * cm])
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#EEF2F6")),
        ("FONTSIZE", (0, 0), (-1, -1), 9),
    ]))
    return [header, table]


def _audit_section(audit: Mapping[str, Any], styles,
                   Table, TableStyle, Paragraph, colors) -> Any:
    """Return the ingest-audit summary block."""
    if not audit:
        return Paragraph(
            "<i>No ingest audit found (artifacts/ingest_audit.json).</i>",
            styles["BodyText"],
        )
    rows = audit.get("rows", []) or []
    header = Paragraph("Ingest audit — per-file rows", styles["Heading2"])
    table_rows: list[list[str]] = [["File", "Family", "Rows in sample"]]
    for row in rows:
        table_rows.append([
            str(row.get("file", ""))[:40],
            str(row.get("family", "")),
            f"{int(row.get('rows_in_sample', 0)):,}",
        ])
    table = Table(table_rows, colWidths=[8 * cm, 4 * cm, 4 * cm], repeatRows=1)
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE4EC")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return [header, table]


def _figure_block(figure: Mapping[str, Any],
                  explanations: Mapping[str, Mapping[str, Any]],
                  index: int, styles, Image, Paragraph,
                  style_caption, Spacer, tmp_dir: Path) -> list[Any]:
    """Return the renderable elements for one gallery figure."""
    block: list[Any] = []
    title = str(figure.get("title", f"Figure {index}"))
    objective = str(figure.get("objective", ""))
    png_rel = str(figure.get("png_path", ""))
    png_path = (PATHS.repo_root / png_rel) if png_rel else None
    block.append(Paragraph(f"2.{index} {title}", styles["Heading2"]))
    if png_path is not None and png_path.exists():
        try:
            block.append(Image(str(png_path), width=15 * 28.35 / 2.54,
                               height=8.5 * 28.35 / 2.54, kind="proportional"))
        except Exception:  # noqa: BLE001
            block.append(Paragraph(
                f"<i>Could not embed image at {png_rel}.</i>", styles["BodyText"],
            ))
    if objective:
        block.append(Paragraph(f"<b>Objective:</b> {objective}", styles["BodyText"]))
    explainer_key = str(figure.get("explainer_key", ""))
    if explainer_key and explainer_key in explanations:
        block.extend(_explanation_paragraphs(explanations[explainer_key], styles))
    block.append(Spacer(1, 0.4 * 28.35 / 2.54))
    return block


def _explanation_paragraphs(explanation: Mapping[str, Any], styles) -> list[Any]:
    """Return paragraphs for one chart explanation."""
    out: list[Any] = []
    title = explanation.get("title")
    if title:
        out.append(Paragraph(f"<b>{title}</b>", styles["BodyText"]))
    for key, label in (
        ("what", "What it shows"),
        ("why", "Why it matters"),
        ("how", "How to read it"),
    ):
        value = explanation.get(key)
        if value:
            out.append(Paragraph(f"<b>{label}:</b> {value}", styles["BodyText"]))
    return out


def _model_card_block(card: Mapping[str, Any], styles,
                      Table, TableStyle, Paragraph, colors,
                      Spacer) -> list[Any]:
    """Return the renderable elements for one model card."""
    block: list[Any] = []
    block.append(Paragraph(
        f"{card.get('name', 'model')} — v{card.get('version', '?')}",
        styles["Heading1"],
    ))
    block.append(Paragraph(
        f"Family: <b>{card.get('family', '')}</b> · "
        f"Trained: {card.get('trained_at') or 'n/a'}",
        styles["BodyText"],
    ))
    metrics = card.get("metrics") or {}
    if metrics:
        rows = [["Metric", "Value"]]
        for key, value in sorted(metrics.items()):
            try:
                formatted = f"{float(value):.4f}"
            except (TypeError, ValueError):
                formatted = str(value)
            rows.append([str(key), formatted])
        table = Table(rows, colWidths=[6 * cm, 10 * cm], repeatRows=1)
        table.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE4EC")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        block.extend([Paragraph("Aggregate metrics", styles["Heading2"]), table, Spacer(1, 6)])
    latency = card.get("latency") or {}
    if latency:
        rows = [["Metric", "Value (ms)"]]
        for key, value in sorted(latency.items()):
            try:
                formatted = f"{float(value):.3f}"
            except (TypeError, ValueError):
                formatted = str(value)
            rows.append([str(key), formatted])
        table = Table(rows, colWidths=[6 * cm, 10 * cm], repeatRows=1)
        table.setStyle(TableStyle([
            ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
            ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE4EC")),
            ("FONTSIZE", (0, 0), (-1, -1), 9),
        ]))
        block.extend([Paragraph("Inference latency", styles["Heading2"]), table, Spacer(1, 6)])
    for label, key in (
        ("Intended use", "intended_use"),
        ("Out of scope", "out_of_scope"),
    ):
        value = card.get(key)
        if value:
            block.extend([Paragraph(label, styles["Heading2"]),
                          Paragraph(str(value), styles["BodyText"]),
                          Spacer(1, 4)])
    failures = card.get("known_failure_modes") or []
    if failures:
        block.append(Paragraph("Known failure modes", styles["Heading2"]))
        for entry in failures:
            block.append(Paragraph(f"• {entry}", styles["BodyText"]))
        block.append(Spacer(1, 4))
    mitigations = card.get("mitigations") or []
    if mitigations:
        block.append(Paragraph("Mitigations", styles["Heading2"]))
        for entry in mitigations:
            block.append(Paragraph(f"• {entry}", styles["BodyText"]))
        block.append(Spacer(1, 4))
    return block


def _sample_verdicts_block(verdicts: Sequence[Mapping[str, Any]], styles,
                           Table, TableStyle, Paragraph,
                           colors, style_code) -> list[Any]:
    """Return the renderable elements for the sample-verdicts section."""
    rows: list[list[Any]] = [[
        "Packet label", "Verdict", "Risk", "Family", "Confidence", "Explanation",
    ]]
    for verdict in verdicts:
        packet = str(verdict.get("packet_label", ""))
        verdict_label = str(verdict.get("verdict", ""))
        score = str(verdict.get("risk_score", ""))
        family = str(verdict.get("family", ""))
        confidence = verdict.get("confidence")
        try:
            confidence_str = f"{float(confidence):.2f}" if confidence is not None else ""
        except (TypeError, ValueError):
            confidence_str = str(confidence)
        narrative = verdict.get("narrative") or {}
        explanation = ""
        if isinstance(narrative, Mapping):
            explanation = str(narrative.get("full_text", ""))
        if not explanation:
            explanation = str(verdict.get("explanation", ""))
        rows.append([
            Paragraph(packet, style_code),
            verdict_label,
            score,
            family,
            confidence_str,
            Paragraph(explanation[:400], styles["BodyText"]),
        ])
    table = Table(
        rows,
        colWidths=[3.2 * 28.35 / 2.54, 2.2 * 28.35 / 2.54, 1.4 * 28.35 / 2.54,
                   2.8 * 28.35 / 2.54, 1.8 * 28.35 / 2.54, 5.6 * 28.35 / 2.54],
        repeatRows=1,
    )
    table.setStyle(TableStyle([
        ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#12212B")),
        ("INNERGRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#22333F")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE4EC")),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    return [table]


# --------------------------------------------------------------------------- #
# Public convenience
# --------------------------------------------------------------------------- #
def generate_report(sample_verdicts: Sequence[Mapping[str, Any]] | None = None,
                    output_path: Path | None = None) -> Path:
    """One-click entry: collect inputs and render the PDF.

    Args:
        sample_verdicts: Optional sample verdicts to embed.
        output_path: Optional destination path.

    Returns:
        The destination path.

    Raises:
        ModelError: If rendering fails.
    """
    inputs = collect_inputs(sample_verdicts=sample_verdicts)
    return render_report(inputs, output_path=output_path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Generate the CybersecurityEDA PDF report")
    parser.add_argument("--output", type=Path, default=None,
                        help="Optional output path (default: artifacts/reports/report.pdf)")
    args = parser.parse_args()
    try:
        path = generate_report(output_path=args.output)
    except ModelError as exc:
        _LOG.error("pdf report generation failed", extra={"error": str(exc)})
        sys.exit(1)
    print(f"Wrote {rel(path)}")