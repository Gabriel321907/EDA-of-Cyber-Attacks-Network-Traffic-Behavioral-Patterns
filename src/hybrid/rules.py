# FILE: src/hybrid/rules.py
"""Declarative rule engine for the hybrid detector.

Rules are loaded from ``src/hybrid/rules.yaml`` (a bundled default file)
or from any caller-provided YAML. Each rule is a small declarative
predicate over a row's canonical features. Supported predicate kinds:

* ``threshold`` — ``feature >= value`` or ``feature <= value``
* ``between``   — ``lo <= feature <= hi``
* ``in``        — ``feature in {values}``
* ``eq``/``neq`` — equality against a literal
* ``and``       — list of sub-predicates (all must hold)
* ``or``        — list of sub-predicates (at least one holds)

Evaluation is vectorised (whole-frame, no per-row Python loop) so the
engine scales to full-frame batches and the serving path.

Each rule carries:

    id             stable identifier (used in verdicts and the narrative)
    family         the attack family the rule targets
    severity       contribution weight in ``[0, 1]``
    description    short human summary
    predicate      the declarative condition
    attack_ref     optional MITRE technique id (populated later by
                   ``src.explain.mitre``)

Synopsis objective served: §4.8 hybrid — declarative rule engine.

Side effects: none. The rule bundle is a plain Python object.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from config.paths import PATHS, rel
from src.utils.io import read_yaml
from src.utils.logger import get_logger
from src.utils.validate import HybridError

_LOG = get_logger("hybrid.rules")

DEFAULT_RULES_PATH: Path = PATHS.src / "hybrid" / "rules.yaml"


# --------------------------------------------------------------------------- #
# Rule dataclass
# --------------------------------------------------------------------------- #
@dataclass
class Rule:
    """One declarative detection rule.

    Attributes:
        id: Stable identifier.
        family: Target attack family.
        severity: Contribution weight in ``[0, 1]``.
        description: Human summary.
        predicate: Declarative predicate (see module docstring).
        attack_ref: Optional MITRE technique id.
    """

    id: str
    family: str
    severity: float
    description: str
    predicate: dict[str, Any]
    attack_ref: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with the rule's fields.
        """
        return asdict(self)


@dataclass
class RuleHit:
    """Result of evaluating a rule against a DataFrame.

    Attributes:
        rule_id: Identifier of the matching rule.
        family: Target family.
        severity: Contribution weight.
        mask: Boolean ``Series`` (index matching the input DataFrame)
            marking the rows that triggered the rule.
        n_hits: Number of rows matched.
    """

    rule_id: str
    family: str
    severity: float
    mask: pd.Series = field(default_factory=lambda: pd.Series(dtype=bool))
    n_hits: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a compact summary (no mask).

        Returns:
            Dict with rule metadata and hit count.
        """
        return {
            "rule_id": self.rule_id,
            "family": self.family,
            "severity": float(self.severity),
            "n_hits": int(self.n_hits),
        }


# --------------------------------------------------------------------------- #
# RuleSet
# --------------------------------------------------------------------------- #
class RuleSet:
    """A collection of :class:`Rule` objects evaluated together.

    Attributes:
        rules: Ordered list of rules.
        source: Where the rules were loaded from (for logs).
    """

    def __init__(self, rules: Sequence[Rule], source: str = "<in-memory>") -> None:
        self.rules: list[Rule] = list(rules)
        self.source: str = source

    # ------------------------------------------------------------------ #
    # Evaluation
    # ------------------------------------------------------------------ #
    def evaluate(self, df: pd.DataFrame) -> list[RuleHit]:
        """Evaluate every rule against ``df``.

        Args:
            df: Input DataFrame with canonical columns.

        Returns:
            List of :class:`RuleHit`, one per rule, in the same order as
            :attr:`rules`. Rules whose required columns are absent produce
            an all-False mask and are logged at debug level.

        Raises:
            HybridError: If the DataFrame is empty.
        """
        if df.empty:
            raise HybridError("cannot evaluate rules on an empty frame")
        hits: list[RuleHit] = []
        for rule in self.rules:
            try:
                mask = _evaluate_predicate(df, rule.predicate)
            except _MissingColumns as exc:
                _LOG.debug(
                    "rule skipped (missing columns)",
                    extra={"rule": rule.id, "missing": str(exc)},
                )
                mask = pd.Series(False, index=df.index)
            except _InvalidPredicate as exc:
                _LOG.warning(
                    "rule has invalid predicate",
                    extra={"rule": rule.id, "error": str(exc)},
                )
                mask = pd.Series(False, index=df.index)
            hits.append(
                RuleHit(
                    rule_id=rule.id,
                    family=rule.family,
                    severity=rule.severity,
                    mask=mask,
                    n_hits=int(mask.sum()),
                )
            )
        return hits

    def any_hit(self, df: pd.DataFrame) -> pd.Series:
        """Return a boolean series flagging rows that triggered any rule.

        Args:
            df: Input DataFrame.

        Returns:
            Boolean Series (index matching ``df``).
        """
        if df.empty:
            return pd.Series(False, index=df.index)
        combined = pd.Series(False, index=df.index)
        for hit in self.evaluate(df):
            combined = combined | hit.mask
        return combined

    def hit_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a ``(n_rows, n_rules)`` ``uint8`` matrix of hits.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with one column per rule id, aligned to ``df.index``.
        """
        if df.empty:
            return pd.DataFrame(index=df.index)
        columns: dict[str, pd.Series] = {}
        for hit in self.evaluate(df):
            columns[hit.rule_id] = hit.mask.astype("uint8")
        return pd.DataFrame(columns, index=df.index)

    def describe(self) -> list[dict[str, Any]]:
        """Return a summary list of the rule set.

        Returns:
            List of dicts with rule metadata.
        """
        return [rule.as_dict() for rule in self.rules]

    def families(self) -> list[str]:
        """Return the sorted list of families targeted by the rule set.

        Returns:
            Sorted list of family ids.
        """
        return sorted({rule.family for rule in self.rules})


# --------------------------------------------------------------------------- #
# Predicate evaluation
# --------------------------------------------------------------------------- #
class _MissingColumns(Exception):
    """Raised internally when a rule references a missing column."""


class _InvalidPredicate(Exception):
    """Raised internally for a malformed predicate."""


def _evaluate_predicate(df: pd.DataFrame, predicate: Mapping[str, Any]) -> pd.Series:
    """Return a boolean Series for a predicate tree evaluated on ``df``.

    Args:
        df: Input DataFrame.
        predicate: Nested predicate dict.

    Returns:
        Boolean Series aligned to ``df.index``.

    Raises:
        _MissingColumns: If a referenced column is not present.
        _InvalidPredicate: If the predicate shape is unknown.
    """
    kind = predicate.get("kind")
    if kind == "and":
        sub = predicate.get("predicates") or []
        if not sub:
            raise _InvalidPredicate("'and' has no sub-predicates")
        result = pd.Series(True, index=df.index)
        for child in sub:
            result = result & _evaluate_predicate(df, child)
        return result
    if kind == "or":
        sub = predicate.get("predicates") or []
        if not sub:
            raise _InvalidPredicate("'or' has no sub-predicates")
        result = pd.Series(False, index=df.index)
        for child in sub:
            result = result | _evaluate_predicate(df, child)
        return result
    if kind == "threshold":
        return _threshold(df, predicate)
    if kind == "between":
        return _between(df, predicate)
    if kind == "in":
        return _in_set(df, predicate)
    if kind == "eq":
        return _equality(df, predicate, positive=True)
    if kind == "neq":
        return _equality(df, predicate, positive=False)
    raise _InvalidPredicate(f"unknown predicate kind {kind!r}")


def _column(df: pd.DataFrame, name: str) -> pd.Series:
    """Fetch ``df[name]`` or raise :class:`_MissingColumns`.

    Args:
        df: Input DataFrame.
        name: Column name.

    Returns:
        The column as a Series.

    Raises:
        _MissingColumns: If the column is absent.
    """
    if name not in df.columns:
        raise _MissingColumns(name)
    return df[name]


def _threshold(df: pd.DataFrame, predicate: Mapping[str, Any]) -> pd.Series:
    """Evaluate a threshold predicate.

    Args:
        df: Input DataFrame.
        predicate: ``{"kind": "threshold", "feature": ..., "op": ...,
            "value": ...}``.

    Returns:
        Boolean Series.

    Raises:
        _MissingColumns: If the feature is missing.
        _InvalidPredicate: If the predicate is malformed.
    """
    feature = predicate.get("feature")
    op = predicate.get("op", ">=")
    value = predicate.get("value")
    if not isinstance(feature, str) or value is None:
        raise _InvalidPredicate("threshold predicate requires 'feature' and 'value'")
    series = _column(df, feature)
    try:
        numeric = pd.to_numeric(series, errors="coerce")
    except (TypeError, ValueError) as exc:
        raise _InvalidPredicate(f"non-numeric feature {feature!r}") from exc
    if op == ">=":
        return numeric >= float(value)
    if op == ">":
        return numeric > float(value)
    if op == "<=":
        return numeric <= float(value)
    if op == "<":
        return numeric < float(value)
    raise _InvalidPredicate(f"unknown threshold operator {op!r}")


def _between(df: pd.DataFrame, predicate: Mapping[str, Any]) -> pd.Series:
    """Evaluate a between predicate.

    Args:
        df: Input DataFrame.
        predicate: ``{"kind": "between", "feature": ..., "lo": ...,
            "hi": ...}``.

    Returns:
        Boolean Series.
    """
    feature = predicate.get("feature")
    lo = predicate.get("lo")
    hi = predicate.get("hi")
    if not isinstance(feature, str) or lo is None or hi is None:
        raise _InvalidPredicate("between predicate requires 'feature', 'lo', 'hi'")
    numeric = pd.to_numeric(_column(df, feature), errors="coerce")
    return (numeric >= float(lo)) & (numeric <= float(hi))


def _in_set(df: pd.DataFrame, predicate: Mapping[str, Any]) -> pd.Series:
    """Evaluate an ``in`` predicate.

    Args:
        df: Input DataFrame.
        predicate: ``{"kind": "in", "feature": ..., "values": [...]}``.

    Returns:
        Boolean Series.
    """
    feature = predicate.get("feature")
    values = predicate.get("values")
    if not isinstance(feature, str) or not isinstance(values, (list, tuple, set)):
        raise _InvalidPredicate("in predicate requires 'feature' and 'values'")
    series = _column(df, feature)
    return series.isin(list(values))


def _equality(df: pd.DataFrame, predicate: Mapping[str, Any], positive: bool) -> pd.Series:
    """Evaluate an ``eq`` / ``neq`` predicate.

    Args:
        df: Input DataFrame.
        predicate: ``{"kind": "eq"|"neq", "feature": ..., "value": ...}``.
        positive: ``True`` for ``eq``, ``False`` for ``neq``.

    Returns:
        Boolean Series.
    """
    feature = predicate.get("feature")
    value = predicate.get("value")
    if not isinstance(feature, str) or value is None:
        raise _InvalidPredicate("eq/neq predicate requires 'feature' and 'value'")
    series = _column(df, feature)
    mask = series == value
    return mask if positive else ~mask


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_rules(path: Path | None = None) -> RuleSet:
    """Load a rule set from YAML.

    Args:
        path: Path to a YAML file. Defaults to
            :data:`DEFAULT_RULES_PATH`.

    Returns:
        A :class:`RuleSet`.

    Raises:
        HybridError: If the file is missing, malformed, or contains an
            invalid rule entry.
    """
    target = path or DEFAULT_RULES_PATH
    if not target.exists():
        raise HybridError(f"rules file not found: {rel(target)}")
    try:
        payload = read_yaml(target)
    except Exception as exc:  # noqa: BLE001
        raise HybridError(f"failed reading rules: {exc}") from exc
    if not isinstance(payload, dict) or "rules" not in payload:
        raise HybridError(f"rules file must be a mapping with a 'rules' key: {rel(target)}")
    raw_rules = payload["rules"]
    if not isinstance(raw_rules, list) or not raw_rules:
        raise HybridError(f"rules list is empty in {rel(target)}")

    rules: list[Rule] = []
    for i, entry in enumerate(raw_rules):
        if not isinstance(entry, dict):
            raise HybridError(f"rule #{i} is not a mapping")
        try:
            rule = Rule(
                id=str(entry["id"]),
                family=str(entry["family"]),
                severity=float(entry.get("severity", 0.5)),
                description=str(entry.get("description", "")),
                predicate=dict(entry["predicate"]),
                attack_ref=str(entry.get("attack_ref", "")),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise HybridError(f"rule #{i} is invalid: {exc}") from exc
        if not 0.0 <= rule.severity <= 1.0:
            raise HybridError(
                f"rule {rule.id!r} severity must be in [0, 1]; got {rule.severity}"
            )
        rules.append(rule)
    _LOG.info(
        "rules loaded",
        extra={"path": rel(target), "n_rules": len(rules)},
    )
    return RuleSet(rules=rules, source=rel(target))


def build_default_ruleset() -> RuleSet:
    """Return a small in-code default rule set.

    Used when no YAML file is present (e.g. unit tests, first-time
    install). The default captures the most distinctive CIC-IDS2018
    patterns without requiring any fitted statistics.

    Returns:
        A :class:`RuleSet`.
    """
    defaults: list[Rule] = [
        Rule(
            id="R_HIGH_SYN",
            family="dos",
            severity=0.55,
            description="High SYN count — possible SYN flood / DoS.",
            predicate={"kind": "threshold", "feature": "syn_flag_cnt", "op": ">=", "value": 5.0},
            attack_ref="T1498.001",
        ),
        Rule(
            id="R_HIGH_PPS",
            family="ddos",
            severity=0.70,
            description="Very high packets per second — volumetric flood.",
            predicate={"kind": "threshold", "feature": "packets_per_second", "op": ">=", "value": 5_000.0},
            attack_ref="T1498",
        ),
        Rule(
            id="R_DNS_PORT",
            family="infiltration",
            severity=0.35,
            description="Non-standard destination port (e.g. tunnelling).",
            predicate={
                "kind": "and",
                "predicates": [
                    {"kind": "threshold", "feature": "dst_port", "op": ">=", "value": 1024.0},
                    {"kind": "threshold", "feature": "dst_port", "op": "<=", "value": 65535.0},
                ],
            },
            attack_ref="T1572",
        ),
        Rule(
            id="R_SQLI_CHAR",
            family="web",
            severity=0.45,
            description="Web traffic with strong fwd byte asymmetry (SQLi/XSS shape).",
            predicate={
                "kind": "and",
                "predicates": [
                    {"kind": "in", "feature": "dst_port", "values": [80, 443, 8080]},
                    {"kind": "threshold", "feature": "fwd_byte_ratio", "op": ">=", "value": 0.9},
                ],
            },
            attack_ref="T1190",
        ),
        Rule(
            id="R_BENIGN_HEALTHY",
            family="benign",
            severity=0.0,
            description="Sanity rule matching rows with nearly symmetric traffic.",
            predicate={
                "kind": "and",
                "predicates": [
                    {"kind": "threshold", "feature": "fwd_byte_ratio", "op": ">=", "value": 0.3},
                    {"kind": "threshold", "feature": "fwd_byte_ratio", "op": "<=", "value": 0.7},
                    {"kind": "threshold", "feature": "rst_flag_cnt", "op": "<=", "value": 1.0},
                ],
            },
            attack_ref="",
        ),
    ]
    return RuleSet(rules=defaults, source="<built-in-default>")


def default_or_load(path: Path | None = None) -> RuleSet:
    """Load a rule set from disk, falling back to the built-in default.

    Args:
        path: Optional YAML path.

    Returns:
        A :class:`RuleSet` (never raises for a missing default path).
    """
    try:
        return load_rules(path)
    except HybridError as exc:
        _LOG.warning(
            "falling back to built-in rule set",
            extra={"error": str(exc)},
        )
        return build_default_ruleset()