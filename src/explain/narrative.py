# FILE: src/explain/narrative.py
"""Human-readable explanation generator.

Turns the raw signals from the hybrid engine and the attribution layers
into a short, templated, three-to-five-sentence narrative per prediction.
The narrative is produced *entirely offline* — no network calls, no LLM —
so the dashboard and API remain usable in air-gapped deployments.

Inputs come from:

* :class:`~src.hybrid.fusion.Verdict` — the fused decision.
* optional SHAP / LIME contributions — top-k features.
* optional FlowLang n-gram attribution — top-k tokens.
* :func:`~src.explain.mitre.tag_mitre_for_row` — technique ids.
* ``src/explain/mitigations.yaml`` — concrete actions per family.

The narrative is stitched from three templates:

1. **What** — the verdict + family + confidence + risk score.
2. **Why** — top rule hits, top anomalous features, top contributing
   n-grams. Layered in priority order so the reader sees the strongest
   signal first.
3. **How to respond** — MITRE tactics + 1–2 mitigations.

A deterministic slot-filling approach ensures identical inputs always
produce identical narratives (important for reproducibility and for
testing).

Synopsis objective served: §4.9 Explain — narrative engine.

Side effects: none unless :func:`load_mitigations` is called.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Sequence

from config.paths import PATHS, rel
from src.explain.mitre import tag_mitre_for_row
from src.hybrid.fusion import Verdict
from src.utils.io import read_yaml
from src.utils.logger import get_logger
from src.utils.validate import ExplainError

_LOG = get_logger("explain.narrative")

MITIGATIONS_PATH: Path = PATHS.src / "explain" / "mitigations.yaml"


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class Narrative:
    """Structured narrative for a single prediction.

    Attributes:
        summary: One-sentence verdict summary.
        why: One-to-two-sentence "why" paragraph.
        response: One-to-two-sentence response paragraph.
        mitigation_actions: List of concrete mitigation strings for the
            family.
        mitre_technique_ids: Ordered technique ids relevant to the row.
        mitre_tactics: Ordered tactics.
        packet_label: The packet label rendered on the dashboard.
        full_text: The narrative as one paragraph.
    """

    summary: str = ""
    why: str = ""
    response: str = ""
    mitigation_actions: list[str] = field(default_factory=list)
    mitre_technique_ids: list[str] = field(default_factory=list)
    mitre_tactics: list[str] = field(default_factory=list)
    packet_label: str = ""
    full_text: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all narrative fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Mitigations loader
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=1)
def load_mitigations() -> dict[str, list[str]]:
    """Load the family → mitigations mapping from YAML.

    Returns:
        Mapping ``family -> list of action strings``. Empty if the YAML
        is missing or malformed.
    """
    if not MITIGATIONS_PATH.exists():
        _LOG.warning("mitigations.yaml missing", extra={"path": rel(MITIGATIONS_PATH)})
        return {}
    try:
        payload = read_yaml(MITIGATIONS_PATH)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("mitigations.yaml unreadable", extra={"error": str(exc)})
        return {}
    if not isinstance(payload, dict):
        return {}
    block = payload.get("mitigations", payload)
    if not isinstance(block, dict):
        return {}
    result: dict[str, list[str]] = {}
    for family, actions in block.items():
        if isinstance(actions, list):
            cleaned = [str(a) for a in actions if isinstance(a, str) and a.strip()]
            if cleaned:
                result[str(family)] = cleaned
        elif isinstance(actions, str) and actions.strip():
            result[str(family)] = [actions.strip()]
    return result


def reset_mitigations_cache() -> None:
    """Clear the mitigations cache (used by tests).

    Side effects:
        Empties the :func:`load_mitigations` LRU cache.
    """
    load_mitigations.cache_clear()


# --------------------------------------------------------------------------- #
# Narrative helpers
# --------------------------------------------------------------------------- #
def _format_feature_evidence(contributions: Sequence[Mapping[str, Any]],
                             max_items: int = 3) -> str:
    """Format the top SHAP/LIME contributions as a comma-separated phrase.

    Args:
        contributions: List of dicts with ``feature`` and either
            ``shap_value`` or ``weight`` and optionally ``value``.
        max_items: Max contributions to include.

    Returns:
        A phrase like ``"flow_duration (↑↑), syn_flag_cnt (↑↑↑)"``. Empty
        string if no contributions.
    """
    if not contributions:
        return ""
    pieces: list[str] = []
    for item in contributions[:max_items]:
        feature = str(item.get("feature", ""))
        if not feature:
            continue
        raw = item.get("shap_value", item.get("weight", 0.0))
        try:
            numeric = float(raw)
        except (TypeError, ValueError):
            numeric = 0.0
        arrow = "↑" if numeric > 0 else "↓"
        magnitude = min(3, 1 + int(abs(numeric) * 10 // 2))
        pieces.append(f"`{feature}` ({arrow * magnitude})")
    return ", ".join(pieces)


def _format_ngram_evidence(tokens: Sequence[tuple[str, float]],
                           max_items: int = 3) -> str:
    """Format the top n-gram attributions as a comma-separated phrase.

    Args:
        tokens: List of ``(token, weight)`` tuples.
        max_items: Maximum number of tokens to include.

    Returns:
        A phrase like ``"dur_hi (↑), proto_tcp (↑)"``. Empty string if no
        tokens.
    """
    if not tokens:
        return ""
    pieces: list[str] = []
    for token, weight in tokens[:max_items]:
        arrow = "↑" if weight > 0 else "↓"
        pieces.append(f"`{token}` ({arrow})")
    return ", ".join(pieces)


def _format_rule_evidence(rule_ids: Sequence[str]) -> str:
    """Format matched rule ids as a comma-separated phrase.

    Args:
        rule_ids: List of rule ids.

    Returns:
        A phrase like ``"R_HIGH_SYN, R_DOS_HULK"``. Empty string if no
        rules fired.
    """
    cleaned = [rid for rid in rule_ids if rid]
    return ", ".join(f"`{rid}`" for rid in cleaned)


def _format_response(mapping: Mapping[str, Any],
                     mitigations: Sequence[str]) -> str:
    """Build the response sentence from MITRE tactics + mitigations.

    Args:
        mapping: Output of :func:`~src.explain.mitre.tag_mitre_for_row`.
        mitigations: Concrete action list for the family.

    Returns:
        A sentence with up to two mitigations. Empty if neither is known.
    """
    tactics = list(mapping.get("tactics", []))
    technique_ids = list(mapping.get("technique_ids", []))
    action_phrase = "; ".join(mitigations[:2]) if mitigations else ""
    if not actions_present(tactics, technique_ids, action_phrase):
        return ""
    clauses: list[str] = []
    if technique_ids:
        clauses.append(
            f"maps to MITRE {', '.join(technique_ids)}"
            + (f" ({'/'.join(tactics)})" if tactics else "")
        )
    if action_phrase:
        clauses.append(f"recommended actions: {action_phrase}")
    return "This " + "; ".join(clauses) + "."


def actions_present(tactics: Sequence[str],
                    technique_ids: Sequence[str],
                    action_phrase: str) -> bool:
    """Return whether any response signal is available.

    Args:
        tactics: Tactics list.
        technique_ids: Technique ids list.
        action_phrase: The mitigation string.

    Returns:
        ``True`` if at least one of the three is non-empty.
    """
    return bool(tactics or technique_ids or action_phrase)


# --------------------------------------------------------------------------- #
# Core builder
# --------------------------------------------------------------------------- #
def build_narrative(verdict: Verdict,
                    feature_contributions: Sequence[Mapping[str, Any]] | None = None,
                    ngram_contributions: Sequence[tuple[str, float]] | None = None,
                    mitigations: Sequence[str] | None = None,
                    max_sentences: int = 5) -> Narrative:
    """Build a compact human-readable narrative for ``verdict``.

    Args:
        verdict: The fused :class:`Verdict` for the row.
        feature_contributions: Optional SHAP / LIME contributions. Each
            item must have ``feature`` and ``shap_value``/``weight``.
        ngram_contributions: Optional FlowLang n-gram pairs
            ``(token, weight)``.
        mitigations: Optional override for the mitigation actions. Defaults
            to the family's entry in ``mitigations.yaml``.
        max_sentences: Cap on the total number of sentences across the
            three sections (default 5).

    Returns:
        A populated :class:`Narrative`. ``summary`` is always non-empty;
        ``why`` and ``response`` may be empty when there is nothing to
        say (e.g. a confident benign verdict with no rule hits).

    Raises:
        ExplainError: If ``verdict`` is not a :class:`Verdict` instance.
    """
    if not isinstance(verdict, Verdict):
        raise ExplainError(f"build_narrative expects a Verdict; got {type(verdict).__name__}")

    family = verdict.family
    mapping = tag_mitre_for_row(family, verdict.label)
    actions = list(mitigations) if mitigations is not None else list(
        load_mitigations().get(family, [])
    )

    # 1. Summary sentence.
    family_display = family.replace("_", " ").title()
    if verdict.verdict == "BENIGN":
        summary = (
            f"Prediction: **BENIGN** {family_display.lower()} traffic "
            f"(confidence {verdict.confidence:.2f}, risk {verdict.risk_score}/100)."
        )
    elif verdict.verdict == "SUSPICIOUS":
        summary = (
            f"Prediction: **SUSPICIOUS** {family_display} — the hybrid engine "
            f"could not confirm malice (confidence {verdict.confidence:.2f}, "
            f"risk {verdict.risk_score}/100)."
        )
    else:
        summary = (
            f"Prediction: **MALICIOUS** {family_display} "
            f"(confidence {verdict.confidence:.2f}, risk {verdict.risk_score}/100) "
            f"classified as `{verdict.packet_label}`."
        )

    # 2. Why sentence(s).
    why_parts: list[str] = []
    rule_phrase = _format_rule_evidence(verdict.matched_rule_ids)
    if rule_phrase:
        why_parts.append(f"Rule matches: {rule_phrase}.")
    feat_phrase = _format_feature_evidence(feature_contributions or [])
    if feat_phrase:
        why_parts.append(f"Top contributing features: {feat_phrase}.")
    ngram_phrase = _format_ngram_evidence(ngram_contributions or [])
    if ngram_phrase:
        why_parts.append(f"Top FlowLang tokens: {ngram_phrase}.")
    if not why_parts and verdict.verdict != "BENIGN":
        why_parts.append(
            f"Layers contributing to the decision: {', '.join(verdict.contributing_layers) or 'none'}."
        )
    why = " ".join(why_parts)

    # 3. Response sentence.
    response = _format_response(mapping, actions)

    # 4. Enforce the sentence cap by trimming the "why" first, then the
    #    "response", never the "summary".
    sentences: list[str] = [summary]
    if why:
        sentences.extend(s for s in why.split(". ") if s.strip())
    if response:
        sentences.append(response)
    total = len(sentences)
    if total > max_sentences:
        keep = max_sentences
        sentences = sentences[:keep]
        # Ensure the final sentence ends with a period.
        sentences[-1] = sentences[-1].rstrip(".") + "."

    full_text = " ".join(s.rstrip() for s in sentences)

    return Narrative(
        summary=summary,
        why=why,
        response=response,
        mitigation_actions=actions,
        mitre_technique_ids=list(mapping.get("technique_ids", [])),
        mitre_tactics=list(mapping.get("tactics", [])),
        packet_label=verdict.packet_label,
        full_text=full_text,
    )


def build_narratives(verdicts: Sequence[Verdict],
                     feature_contributions: Sequence[Sequence[Mapping[str, Any]]] | None = None,
                     ngram_contributions: Sequence[Sequence[tuple[str, float]]] | None = None,
                     mitigations: Sequence[str] | None = None,
                     max_sentences: int = 5) -> list[Narrative]:
    """Build a narrative for each verdict in ``verdicts``.

    Args:
        verdicts: List of :class:`Verdict`.
        feature_contributions: Optional list-of-lists aligned with
            ``verdicts``.
        ngram_contributions: Optional list-of-lists aligned with
            ``verdicts``.
        mitigations: Optional override for mitigation actions (applies to
            every row).
        max_sentences: Sentence cap per narrative.

    Returns:
        List of :class:`Narrative`, one per verdict.

    Raises:
        ExplainError: If the contribution lists do not align with
            ``verdicts``.
    """
    n = len(verdicts)
    if feature_contributions is not None and len(feature_contributions) != n:
        raise ExplainError(
            f"feature_contributions length {len(feature_contributions)} != verdicts length {n}"
        )
    if ngram_contributions is not None and len(ngram_contributions) != n:
        raise ExplainError(
            f"ngram_contributions length {len(ngram_contributions)} != verdicts length {n}"
        )
    out: list[Narrative] = []
    for i, v in enumerate(verdicts):
        feats = feature_contributions[i] if feature_contributions is not None else None
        grams = ngram_contributions[i] if ngram_contributions is not None else None
        out.append(
            build_narrative(
                verdict=v,
                feature_contributions=feats,
                ngram_contributions=grams,
                mitigations=mitigations,
                max_sentences=max_sentences,
            )
        )
    return out


# --------------------------------------------------------------------------- #
# Convenience: one-shot narrative from a mapping
# --------------------------------------------------------------------------- #
def narrative_from_mapping(verdict_dict: Mapping[str, Any],
                           feature_contributions: Sequence[Mapping[str, Any]] | None = None,
                           ngram_contributions: Sequence[tuple[str, float]] | None = None) -> dict[str, Any]:
    """Build a narrative from a JSON-shaped verdict (as returned by the API).

    Args:
        verdict_dict: A dict produced by :meth:`Verdict.as_dict`.
        feature_contributions: Optional SHAP / LIME contributions.
        ngram_contributions: Optional n-gram contributions.

    Returns:
        The narrative as a JSON-ready dict.

    Raises:
        ExplainError: If ``verdict_dict`` is malformed.
    """
    try:
        from src.hybrid.risk_score import RiskBreakdown

        breakdown_raw = verdict_dict.get("breakdown", {}) or {}
        breakdown = RiskBreakdown(
            rule_hit=float(breakdown_raw.get("rule_hit", 0.0)),
            anomaly=float(breakdown_raw.get("anomaly", 0.0)),
            model_confidence=float(breakdown_raw.get("model_confidence", 0.0)),
            family_severity=float(breakdown_raw.get("family_severity", 0.0)),
            weights={k: float(v) for k, v in (breakdown_raw.get("weights", {}) or {}).items()},
            raw=float(breakdown_raw.get("raw", 0.0)),
        )
        verdict = Verdict(
            verdict=str(verdict_dict.get("verdict", "BENIGN")),
            risk_score=int(verdict_dict.get("risk_score", 0)),
            breakdown=breakdown,
            family=str(verdict_dict.get("family", "benign")),
            label=str(verdict_dict.get("label", "benign")),
            confidence=float(verdict_dict.get("confidence", 0.0)),
            packet_label=str(verdict_dict.get("packet_label", "benign-pkt")),
            contributing_layers=list(verdict_dict.get("contributing_layers", [])),
            matched_rule_ids=list(verdict_dict.get("matched_rule_ids", [])),
            mitre_techniques=list(verdict_dict.get("mitre_techniques", [])),
        )
    except (TypeError, ValueError) as exc:
        raise ExplainError(f"invalid verdict_dict: {exc}") from exc

    narrative = build_narrative(
        verdict=verdict,
        feature_contributions=feature_contributions,
        ngram_contributions=ngram_contributions,
    )
    return narrative.as_dict()