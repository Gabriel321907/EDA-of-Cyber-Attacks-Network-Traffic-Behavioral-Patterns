# FILE: src/eval/report_card.py
"""Model card generation (JSON + Markdown) and side-by-side comparison.

Produces, for every model:

* ``artifacts/reports/model_card_<name>.json`` — a structured record
  consumable by the API and the dashboard.
* ``artifacts/reports/model_card_<name>.md`` — a human-readable model card
  containing intended use, limitations, known failure modes, and metric
  tables.
* ``artifacts/reports/compare.html`` — a side-by-side comparison table of
  every model card produced so far.

PDF generation lives in :mod:`src.eval.pdf_report` (ADR-003).

Synopsis objective served: §4.10 eval (report_card), §9 "model cards with
intended use, limits, known failure modes per family".

Side effects: writes the model card JSON, Markdown, and comparison HTML.
"""

from __future__ import annotations

import datetime as _dt
import html
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from config.paths import PATHS, rel
from src.utils.hash import hash_git_state, sha256_file
from src.utils.io import read_json, write_json, write_text
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("eval.report_card")


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ModelCard:
    """Structured model card.

    Attributes:
        name: Model name (e.g. ``"flowlang_linear"``).
        version: Semver of the model artifact.
        family: Model family (``"nlp"``, ``"deep"``, ``"ann"``,
            ``"classical"``).
        generated_at: ISO-8601 timestamp.
        trained_at: ISO-8601 timestamp of the training run (if known).
        intended_use: Short description of what the model is for.
        out_of_scope: Short description of what the model must not be
            used for.
        metrics: Dict of aggregate metrics (accuracy, macro_f1, mcc, …).
        per_class: ``classification_report(output_dict=True)`` (may be
            empty).
        confusion: ``n_classes × n_classes`` matrix as lists (may be
            empty).
        latency: Dict with ``p50_ms``, ``p95_ms``, etc.
        dataset_manifest_sha: SHA-256 of the sample manifest used for
            training.
        git_commit: Git commit hash of the repository.
        git_branch: Git branch.
        known_failure_modes: List of known failure modes.
        mitigations: List of mitigation/remediation notes.
        notes: Free-form notes.
        training_config: Serialised training config (for provenance).
    """

    name: str
    version: str
    family: str
    generated_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    trained_at: str = ""
    intended_use: str = ""
    out_of_scope: str = ""
    metrics: dict[str, float] = field(default_factory=dict)
    per_class: dict[str, Any] = field(default_factory=dict)
    confusion: list[list[int]] = field(default_factory=list)
    latency: dict[str, float] = field(default_factory=dict)
    dataset_manifest_sha: str = ""
    git_commit: str = ""
    git_branch: str = ""
    known_failure_modes: list[str] = field(default_factory=list)
    mitigations: list[str] = field(default_factory=list)
    notes: str = ""
    training_config: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Defaults per model family
# --------------------------------------------------------------------------- #
_FAMILY_DEFAULTS: dict[str, dict[str, Any]] = {
    "nlp": {
        "intended_use": (
            "Classify individual network-flow rows serialised as FlowLang token "
            "strings into canonical attack labels and families. Best suited to "
            "batch triage and analyst-assisted review where the per-row cost of "
            "a false negative is high."
        ),
        "out_of_scope": (
            "Not a real-time signature engine; not a substitute for a full NIDS; "
            "do not deploy to an unprotected edge without human review of "
            "SUSPICIOUS and MALICIOUS verdicts."
        ),
        "known_failure_modes": [
            "New attack families that are not present in the training corpus are classified as the nearest seen family — treat low-confidence predictions (< 0.55) as 'unclassified'.",
            "The TF-IDF vocabulary is fixed at training time; a large shift in feature scale can push many tokens into a single bucket and degrade recall.",
            "Rare labels present with fewer than 500 training rows per fold are poorly calibrated; prefer per-class probability over the hard label.",
        ],
        "mitigations": [
            "Retrain quarterly on the latest manifest.",
            "Gate MALICIOUS verdicts behind the hybrid engine's rules layer.",
            "Enable drift monitoring on the TF-IDF vocabulary hash (see Live Monitor).",
        ],
    },
    "deep": {
        "intended_use": (
            "Sequence classifier (CNN-LSTM) over short windows of flow features "
            "for high-precision triage of unseen attacks, paired with a benign "
            "autoencoder for unsupervised anomaly scoring."
        ),
        "out_of_scope": (
            "Not to be used to explain *why* a flow is malicious without SHAP / "
            "LIME — the raw softmax is not a justification. Not a replacement "
            "for the ANN or NLP model in environments without GPU acceleration."
        ),
        "known_failure_modes": [
            "Adversarial flows that mimic the benign distribution defeat the autoencoder; the supervised head still classifies them but the anomaly layer will not flag them.",
            "Mixed-precision training on GPUs introduces small numerical drift; retrain on the same hardware class as production serving.",
            "The autoencoder's p99.5 threshold is calibrated on benign traffic from the training manifest; new benign protocols may exceed it and produce false positives.",
        ],
        "mitigations": [
            "Run drift monitoring on the autoencoder reconstruction error weekly.",
            "Combine anomaly flags with the rules layer before raising a MALICIOUS verdict.",
            "Retrain the autoencoder on every quarterly manifest refresh.",
        ],
    },
    "ann": {
        "intended_use": (
            "Fast tabular classifier (sklearn or Keras MLP) used as the primary "
            "batched predictor when GPU acceleration is unavailable. Provides "
            "well-calibrated posteriors that the hybrid engine fuses with the "
            "rules and anomaly layers."
        ),
        "out_of_scope": (
            "Not a substitute for the deep model when long-range temporal "
            "structure matters; the ANN sees one row at a time and cannot model "
            "sequences."
        ),
        "known_failure_modes": [
            "The sklearn MLP has no built-in uncertainty estimate; use the Keras variant with dropout when posteriors must be trusted.",
            "Feature scaling must be applied with the *training* scaler — using a different scaler at serving time degrades accuracy silently.",
            "Class-weighted training inflates the recall of rare labels and can produce false positives on benign flows; tune `class_weight` per deployment.",
        ],
        "mitigations": [
            "Persist the fitted scaler inside the model bundle (handled by `src.cleaning.cleaner.save_cleaner_state`).",
            "Pin the exact scikit-learn / Keras versions in `requirements.txt`.",
            "Run the drift monitor against the training distribution every week.",
        ],
    },
    "classical": {
        "intended_use": (
            "Baselines (RandomForest, XGBoost, LogisticRegression) used for "
            "model comparison and to sanity-check the deep and NLP models. "
            "Never deployed as the primary verdict source."
        ),
        "out_of_scope": (
            "Do not deploy a baseline as the production classifier; use it only "
            "for the compare.html report and regression checks."
        ),
        "known_failure_modes": [
            "Tree ensembles memorize feature scales from the training manifest; any change to the cleaner scaler invalidates them.",
            "Logistic Regression is sensitive to class imbalance even with `class_weight='balanced'`; inspect per-class metrics before drawing conclusions.",
        ],
        "mitigations": [
            "Retrain alongside the deep and ANN models on every manifest refresh.",
            "Compare against the deep model in the model-card report before promoting.",
        ],
    },
}


# --------------------------------------------------------------------------- #
# Builders
# --------------------------------------------------------------------------- #
def build_model_card(name: str,
                     version: str,
                     family: str,
                     metrics: Mapping[str, float] | None = None,
                     per_class: Mapping[str, Any] | None = None,
                     confusion: Sequence[Sequence[int]] | None = None,
                     latency: Mapping[str, float] | None = None,
                     trained_at: str = "",
                     training_config: Mapping[str, Any] | None = None,
                     notes: str = "",
                     overrides: Mapping[str, Any] | None = None) -> ModelCard:
    """Build a :class:`ModelCard` with sensible per-family defaults.

    Args:
        name: Model name.
        version: Semver of the model artifact.
        family: Model family id (``"nlp"``, ``"deep"``, ``"ann"``,
            ``"classical"``).
        metrics: Aggregate metrics dict.
        per_class: Per-class metrics dict.
        confusion: Confusion matrix.
        latency: Latency dict (``p50_ms``, …).
        trained_at: Training timestamp.
        training_config: Serialised training config.
        notes: Free-form notes.
        overrides: Optional override of any default field
            (``intended_use``, ``known_failure_modes``, etc.).

    Returns:
        A populated :class:`ModelCard`.
    """
    defaults = _FAMILY_DEFAULTS.get(family, {})
    manifest_sha = _manifest_sha()
    git = hash_git_state(PATHS.repo_root)
    card = ModelCard(
        name=str(name),
        version=str(version),
        family=str(family),
        trained_at=str(trained_at),
        intended_use=str(defaults.get("intended_use", "")),
        out_of_scope=str(defaults.get("out_of_scope", "")),
        metrics={k: float(v) for k, v in (metrics or {}).items() if _is_number(v)},
        per_class=dict(per_class or {}),
        confusion=[[int(v) for v in row] for row in (confusion or [])],
        latency={k: float(v) for k, v in (latency or {}).items() if _is_number(v)},
        dataset_manifest_sha=manifest_sha,
        git_commit=str(git.get("commit", "")),
        git_branch=str(git.get("branch", "")),
        known_failure_modes=list(defaults.get("known_failure_modes", [])),
        mitigations=list(defaults.get("mitigations", [])),
        notes=str(notes),
        training_config=dict(training_config or {}),
    )
    if overrides:
        for key, value in overrides.items():
            if hasattr(card, key):
                setattr(card, key, value)
    return card


def _is_number(value: Any) -> bool:
    """Return ``True`` if ``value`` is a finite number.

    Args:
        value: Any value.

    Returns:
        Boolean flag.
    """
    try:
        import math

        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _manifest_sha() -> str:
    """Return the SHA-256 of the sample manifest, or empty string.

    Returns:
        Hex digest.
    """
    path = PATHS.sample_manifest
    if not path.exists():
        return ""
    try:
        return sha256_file(path)
    except Exception:  # noqa: BLE001
        return ""


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def card_json_path(name: str) -> Path:
    """Return the JSON model-card path for ``name``.

    Args:
        name: Model name.

    Returns:
        Absolute path under ``artifacts/reports/``.
    """
    return PATHS.artifacts_reports / f"model_card_{name}.json"


def card_md_path(name: str) -> Path:
    """Return the Markdown model-card path for ``name``.

    Args:
        name: Model name.

    Returns:
        Absolute path under ``artifacts/reports/``.
    """
    return PATHS.artifacts_reports / f"model_card_{name}.md"


def write_model_card(card: ModelCard) -> dict[str, Path]:
    """Persist a model card as JSON and Markdown.

    Args:
        card: The :class:`ModelCard` to persist.

    Returns:
        Mapping with ``json`` and ``markdown`` destination paths.

    Side effects:
        Writes the two files under ``artifacts/reports/``.
    """
    json_path = card_json_path(card.name)
    md_path = card_md_path(card.name)
    write_json(card.as_dict(), json_path, indent=2)
    write_text(_to_markdown(card), md_path)
    _LOG.info(
        "wrote model card",
        extra={"card_name": card.name, "path": rel(md_path)},
    )
    return {"json": json_path, "markdown": md_path}


def load_model_card(name: str) -> ModelCard:
    """Load a persisted model card.

    Args:
        name: Model name.

    Returns:
        A :class:`ModelCard`.

    Raises:
        ModelError: If the card is missing or malformed.
    """
    path = card_json_path(name)
    if not path.exists():
        raise ModelError(f"model card not found: {rel(path)}")
    payload = read_json(path)
    if not isinstance(payload, dict):
        raise ModelError(f"model card is not a mapping: {rel(path)}")
    try:
        return ModelCard(**{
            k: payload[k] for k in payload
            if k in ModelCard.__dataclass_fields__  # type: ignore[attr-defined]
        })
    except TypeError as exc:
        raise ModelError(f"invalid model card: {exc}") from exc


def list_model_cards() -> list[str]:
    """Return the sorted list of model names with a persisted card.

    Returns:
        List of model names.
    """
    if not PATHS.artifacts_reports.exists():
        return []
    return sorted(
        p.stem[len("model_card_"):]
        for p in PATHS.artifacts_reports.glob("model_card_*.json")
    )


# --------------------------------------------------------------------------- #
# Markdown rendering
# --------------------------------------------------------------------------- #
def _to_markdown(card: ModelCard) -> str:
    """Render a model card as Markdown.

    Args:
        card: The model card.

    Returns:
        Markdown string.
    """
    lines: list[str] = []
    lines.append(f"# Model Card — {card.name}")
    lines.append("")
    lines.append(f"- **Version:** `{card.version}`")
    lines.append(f"- **Family:** `{card.family}`")
    lines.append(f"- **Generated:** {card.generated_at}")
    if card.trained_at:
        lines.append(f"- **Trained:** {card.trained_at}")
    if card.git_commit:
        lines.append(f"- **Git commit:** `{card.git_commit}` ({card.git_branch or 'main'})")
    if card.dataset_manifest_sha:
        lines.append(f"- **Dataset manifest sha256:** `{card.dataset_manifest_sha}`")
    lines.append("")

    if card.metrics:
        lines.append("## Aggregate metrics")
        lines.append("")
        lines.append("| Metric | Value |")
        lines.append("|---|---|")
        for key, value in sorted(card.metrics.items()):
            lines.append(f"| `{key}` | {float(value):.4f} |")
        lines.append("")

    if card.latency:
        lines.append("## Inference latency")
        lines.append("")
        lines.append("| Metric | Value (ms) |")
        lines.append("|---|---|")
        for key, value in sorted(card.latency.items()):
            try:
                # Try to format as a float if possible
                lines.append(f"| `{key}` | {float(value):.3f} |")
            except (ValueError, TypeError):
                # If it's a string or boolean, just print it directly
                lines.append(f"| `{key}` | {value} |")
        lines.append("")

    if card.per_class:
        lines.append("## Per-class metrics")
        lines.append("")
        lines.append("| Class | Precision | Recall | F1-score | Support |")
        lines.append("|---|---|---|---|---|")
        for cls, block in card.per_class.items():
            if not isinstance(block, dict):
                continue
            if "precision" not in block or "recall" not in block:
                continue
            lines.append(
                "| {cls} | {p:.4f} | {r:.4f} | {f:.4f} | {s} |".format(
                    cls=html.escape(str(cls)),
                    p=float(block.get("precision", 0.0)),
                    r=float(block.get("recall", 0.0)),
                    f=float(block.get("f1-score", block.get("f1", 0.0))),
                    s=int(block.get("support", 0)),
                )
            )
        lines.append("")

    if card.confusion:
        classes = list(card.per_class.keys())[: len(card.confusion)]
        if not classes:
            classes = [f"class_{i}" for i in range(len(card.confusion))]
        lines.append("## Confusion matrix")
        lines.append("")
        header = "| actual \\ predicted | " + " | ".join(classes) + " |"
        sep = "|---|" + "|".join("---" for _ in classes) + "|"
        lines.append(header)
        lines.append(sep)
        for i, row in enumerate(card.confusion):
            label = classes[i] if i < len(classes) else f"class_{i}"
            lines.append(
                "| {label} | ".format(label=label)
                + " | ".join(str(int(v)) for v in row)
                + " |"
            )
        lines.append("")

    if card.intended_use:
        lines.append("## Intended use")
        lines.append("")
        lines.append(card.intended_use)
        lines.append("")

    if card.out_of_scope:
        lines.append("## Out of scope")
        lines.append("")
        lines.append(card.out_of_scope)
        lines.append("")

    if card.known_failure_modes:
        lines.append("## Known failure modes")
        lines.append("")
        for entry in card.known_failure_modes:
            lines.append(f"- {entry}")
        lines.append("")

    if card.mitigations:
        lines.append("## Mitigations")
        lines.append("")
        for entry in card.mitigations:
            lines.append(f"- {entry}")
        lines.append("")

    if card.training_config:
        lines.append("## Training configuration")
        lines.append("")
        lines.append("```json")
        lines.append(json.dumps(card.training_config, indent=2, default=str))
        lines.append("```")
        lines.append("")

    if card.notes:
        lines.append("## Notes")
        lines.append("")
        lines.append(card.notes)
        lines.append("")

    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Comparison HTML
# --------------------------------------------------------------------------- #
def write_compare_html(names: Iterable[str] | None = None) -> Path:
    """Write the side-by-side comparison report ``compare.html``.

    Args:
        names: Optional iterable of model names. Defaults to every model
            card on disk.

    Returns:
        The destination path.

    Side effects:
        Writes ``artifacts/reports/compare.html``.
    """
    names_list = list(names) if names is not None else list_model_cards()
    cards: list[ModelCard] = []
    for name in names_list:
        try:
            cards.append(load_model_card(name))
        except ModelError as exc:
            _LOG.warning(
                "skipping missing card",
                extra={"model_name": name, "error": str(exc)},
            )
    metric_keys = sorted({key for card in cards for key in card.metrics})
    lines: list[str] = []
    lines.append("<!DOCTYPE html>")
    lines.append("<html lang=\"en\"><head>")
    lines.append("<meta charset=\"utf-8\">")
    lines.append("<title>Model comparison</title>")
    lines.append(
        "<style>"
        "body{font-family:Inter,system-ui,sans-serif;background:#05070a;color:#d7e3ea;"
        "padding:32px;max-width:1200px;margin:0 auto}"
        "h1{color:#00f0ff;letter-spacing:0.02em}"
        "table{border-collapse:collapse;width:100%;margin-top:16px}"
        "th,td{border:1px solid #1c2a33;padding:8px 12px;font-size:13px}"
        "th{background:#0b1016;color:#00f0ff;text-align:left}"
        "tr:nth-child(even) td{background:#0b1016}"
        "code{color:#9dff3c}"
        "</style>"
    )
    lines.append("</head><body>")
    lines.append("<h1>Model comparison</h1>")
    lines.append(
        f"<p>Generated {_dt.datetime.utcnow().isoformat(timespec='seconds')}Z "
        f"across {len(cards)} model card(s).</p>"
    )
    if not cards:
        lines.append("<p><em>No model cards found.</em></p></body></html>")
        path = PATHS.artifacts_reports / "compare.html"
        write_text("\n".join(lines), path)
        return path

    lines.append("<table>")
    lines.append("<thead><tr><th>Model</th><th>Family</th><th>Version</th>")
    for key in metric_keys:
        lines.append(f"<th>{html.escape(key)}</th>")
    lines.append("</tr></thead><tbody>")
    for card in cards:
        lines.append("<tr>")
        lines.append(f"<td><code>{html.escape(card.name)}</code></td>")
        lines.append(f"<td>{html.escape(card.family)}</td>")
        lines.append(f"<td>{html.escape(card.version)}</td>")
        for key in metric_keys:
            value = card.metrics.get(key)
            lines.append(
                f"<td>{'—' if value is None else f'{value:.4f}'}</td>"
            )
        lines.append("</tr>")
    lines.append("</tbody></table>")
    lines.append("</body></html>")

    path = PATHS.artifacts_reports / "compare.html"
    write_text("\n".join(lines), path)
    _LOG.info("compare.html written", extra={"path": rel(path), "n_models": len(cards)})
    return path


def build_and_write(name: str,
                    version: str,
                    family: str,
                    metrics: Mapping[str, float] | None = None,
                    per_class: Mapping[str, Any] | None = None,
                    confusion: Sequence[Sequence[int]] | None = None,
                    latency: Mapping[str, float] | None = None,
                    trained_at: str = "",
                    training_config: Mapping[str, Any] | None = None,
                    notes: str = "",
                    overrides: Mapping[str, Any] | None = None,
                    refresh_compare: bool = True) -> ModelCard:
    """Build, persist, and (optionally) refresh the comparison report.

    Args:
        name: Model name.
        version: Semver of the model artifact.
        family: Model family id.
        metrics: Aggregate metrics.
        per_class: Per-class metrics.
        confusion: Confusion matrix.
        latency: Latency dict.
        trained_at: Training timestamp.
        training_config: Serialised training config.
        notes: Free-form notes.
        overrides: Optional field overrides.
        refresh_compare: If ``True`` (default), regenerates
            ``compare.html``.

    Returns:
        The persisted :class:`ModelCard`.
    """
    card = build_model_card(
        name=name,
        version=version,
        family=family,
        metrics=metrics,
        per_class=per_class,
        confusion=confusion,
        latency=latency,
        trained_at=trained_at,
        training_config=training_config,
        notes=notes,
        overrides=overrides,
    )
    write_model_card(card)
    if refresh_compare:
        write_compare_html()
    return card