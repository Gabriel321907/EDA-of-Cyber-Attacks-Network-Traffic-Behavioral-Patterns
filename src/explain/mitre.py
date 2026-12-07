# FILE: src/explain/mitre.py
"""MITRE ATT&CK mapping for CIC-IDS2018 families.

Maps every canonical family id (and, when available, the finer canonical
label) to the corresponding MITRE ATT&CK technique id(s). This is what
:mod:`src.explain.narrative` embeds in the human explanation and what the
dashboard shows on the Prediction Console.

The map is a static data structure, split into two levels:

* ``FAMILY_TECHNIQUES`` — one or more technique ids per family; used as a
  fallback when only the family is known.
* ``LABEL_TECHNIQUES`` — technique ids per canonical label; takes
  precedence when the label is known.

Both maps contain human-readable technique names so the narrative engine
can produce prose without a network call.

Synopsis objective served: §4.9 Explain — MITRE ATT&CK mapping;
user requirement: "MITRE ATT&CK mapping per family with technique IDs in
the narrative output".

Side effects: none.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping

from src.utils.validate import ExplainError


# --------------------------------------------------------------------------- #
# Static technique catalogue (only the ids we actually reference).
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Technique:
    """One MITRE ATT&CK technique.

    Attributes:
        id: The technique id, e.g. ``"T1498.001"``.
        name: The technique name, e.g. ``"Direct Network Flood"``.
        tactic: The tactic the technique belongs to.
        url: The canonical ATT&CK URL for the technique.
    """

    id: str
    name: str
    tactic: str
    url: str = ""

    def as_dict(self) -> dict[str, str]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the technique's fields.
        """
        return asdict(self)


_TECHNIQUES: dict[str, Technique] = {
    "T1110": Technique(
        id="T1110",
        name="Brute Force",
        tactic="Credential Access",
        url="https://attack.mitre.org/techniques/T1110/",
    ),
    "T1110.001": Technique(
        id="T1110.001",
        name="Password Guessing",
        tactic="Credential Access",
        url="https://attack.mitre.org/techniques/T1110/001/",
    ),
    "T1110.003": Technique(
        id="T1110.003",
        name="Password Spraying",
        tactic="Credential Access",
        url="https://attack.mitre.org/techniques/T1110/003/",
    ),
    "T1190": Technique(
        id="T1190",
        name="Exploit Public-Facing Application",
        tactic="Initial Access",
        url="https://attack.mitre.org/techniques/T1190/",
    ),
    "T1059.007": Technique(
        id="T1059.007",
        name="JavaScript",
        tactic="Execution",
        url="https://attack.mitre.org/techniques/T1059/007/",
    ),
    "T1498": Technique(
        id="T1498",
        name="Network Denial of Service",
        tactic="Impact",
        url="https://attack.mitre.org/techniques/T1498/",
    ),
    "T1498.001": Technique(
        id="T1498.001",
        name="Direct Network Flood",
        tactic="Impact",
        url="https://attack.mitre.org/techniques/T1498/001/",
    ),
    "T1498.002": Technique(
        id="T1498.002",
        name="Reflection Amplification",
        tactic="Impact",
        url="https://attack.mitre.org/techniques/T1498/002/",
    ),
    "T1499": Technique(
        id="T1499",
        name="Endpoint Denial of Service",
        tactic="Impact",
        url="https://attack.mitre.org/techniques/T1499/",
    ),
    "T1499.001": Technique(
        id="T1499.001",
        name="OS Exhaustion Flood",
        tactic="Impact",
        url="https://attack.mitre.org/techniques/T1499/001/",
    ),
    "T1071": Technique(
        id="T1071",
        name="Application Layer Protocol",
        tactic="Command and Control",
        url="https://attack.mitre.org/techniques/T1071/",
    ),
    "T1071.001": Technique(
        id="T1071.001",
        name="Web Protocols",
        tactic="Command and Control",
        url="https://attack.mitre.org/techniques/T1071/001/",
    ),
    "T1572": Technique(
        id="T1572",
        name="Protocol Tunneling",
        tactic="Command and Control",
        url="https://attack.mitre.org/techniques/T1572/",
    ),
    "T1041": Technique(
        id="T1041",
        name="Exfiltration Over C2 Channel",
        tactic="Exfiltration",
        url="https://attack.mitre.org/techniques/T1041/",
    ),
    "T1133": Technique(
        id="T1133",
        name="External Remote Services",
        tactic="Initial Access",
        url="https://attack.mitre.org/techniques/T1133/",
    ),
    "T1552": Technique(
        id="T1552",
        name="Unsecured Credentials",
        tactic="Credential Access",
        url="https://attack.mitre.org/techniques/T1552/",
    ),
    "T1046": Technique(
        id="T1046",
        name="Network Service Discovery",
        tactic="Discovery",
        url="https://attack.mitre.org/techniques/T1046/",
    ),
}


# --------------------------------------------------------------------------- #
# Family → technique map
# --------------------------------------------------------------------------- #
FAMILY_TECHNIQUES: dict[str, tuple[str, ...]] = {
    "benign": (),
    "brute_force": ("T1110.001", "T1110"),
    "dos": ("T1498.001", "T1499.001"),
    "ddos": ("T1498.002", "T1498"),
    "web": ("T1190", "T1059.007"),
    "infiltration": ("T1190", "T1046", "T1041"),
    "botnet": ("T1071.001", "T1071"),
    "heartbleed": ("T1190",),
}


# --------------------------------------------------------------------------- #
# Label → technique map (overrides family)
# --------------------------------------------------------------------------- #
LABEL_TECHNIQUES: dict[str, tuple[str, ...]] = {
    "benign": (),
    "ftp_bruteforce": ("T1110.001", "T1133"),
    "ssh_bruteforce": ("T1110.001", "T1133", "T1552"),
    "dos_goldeneye": ("T1498.001",),
    "dos_slowloris": ("T1499.001",),
    "dos_hulk": ("T1498.001",),
    "dos_slowhttptest": ("T1499.001",),
    "ddos_loic_udp": ("T1498.002", "T1498"),
    "ddos_loic_http": ("T1498.002", "T1498"),
    "ddos_hoic": ("T1498.002", "T1498"),
    "web_bruteforce": ("T1110.003", "T1190"),
    "web_xss": ("T1059.007", "T1190"),
    "web_sqli": ("T1190",),
    "infiltration": ("T1190", "T1046", "T1041", "T1572"),
    "bot": ("T1071.001", "T1071"),
    "botnet": ("T1071.001", "T1071"),
    "botnet_ares": ("T1071.001", "T1071"),
    "heartbleed": ("T1190",),
}


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class MitreMapping:
    """MITRE ATT&CK mapping for one predicted row.

    Attributes:
        family: Canonical family id.
        label: Canonical label (or empty string if unavailable).
        technique_ids: Ordered technique ids for this row.
        techniques: Full :class:`Technique` records for those ids.
        tactics: Sorted list of tactics.
    """

    family: str = "benign"
    label: str = ""
    technique_ids: list[str] = field(default_factory=list)
    techniques: list[Technique] = field(default_factory=list)
    tactics: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with techniques expanded.
        """
        return {
            "family": self.family,
            "label": self.label,
            "technique_ids": list(self.technique_ids),
            "techniques": [t.as_dict() for t in self.techniques],
            "tactics": list(self.tactics),
        }


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def lookup_technique(technique_id: str) -> Technique:
    """Return the :class:`Technique` for ``technique_id``.

    Args:
        technique_id: MITRE technique id, e.g. ``"T1498.001"``.

    Returns:
        The technique.

    Raises:
        ExplainError: If the id is unknown.
    """
    key = str(technique_id).strip().upper()
    if key.startswith("T") and key[1:].isdigit():
        # Bare ids like ``"T1498"`` are valid.
        pass
    if key not in _TECHNIQUES:
        raise ExplainError(f"unknown MITRE technique id: {technique_id!r}")
    return _TECHNIQUES[key]


def techniques_for(family: str, label: str = "") -> list[Technique]:
    """Return techniques for the given family/label pair.

    Args:
        family: Canonical family id.
        label: Optional canonical label.

    Returns:
        List of :class:`Technique` in id order. Empty for ``benign``.

    Raises:
        ExplainError: If both the family and the label are unknown.
    """
    family_key = str(family).strip()
    label_key = str(label).strip()
    if family_key == "benign" or label_key == "benign":
        return []
    if label_key and label_key in LABEL_TECHNIQUES:
        ids = LABEL_TECHNIQUES[label_key]
    elif family_key in FAMILY_TECHNIQUES:
        ids = FAMILY_TECHNIQUES[family_key]
    else:
        raise ExplainError(
            f"no MITRE mapping for family={family!r} label={label!r}"
        )
    return [_TECHNIQUES[t] for t in ids if t in _TECHNIQUES]


def map_mitre(family: str, label: str = "") -> MitreMapping:
    """Build a :class:`MitreMapping` for a prediction.

    Args:
        family: Canonical family id.
        label: Optional canonical label.

    Returns:
        A populated :class:`MitreMapping`.

    Raises:
        ExplainError: If neither family nor label is mapped.
    """
    techniques = techniques_for(family, label)
    tactics = sorted({t.tactic for t in techniques})
    return MitreMapping(
        family=str(family),
        label=str(label),
        technique_ids=[t.id for t in techniques],
        techniques=techniques,
        tactics=tactics,
    )


def technique_name(technique_id: str) -> str:
    """Return the human-readable name for a technique id.

    Args:
        technique_id: MITRE technique id.

    Returns:
        The technique name.

    Raises:
        ExplainError: If the id is unknown.
    """
    return lookup_technique(technique_id).name


def available_families() -> list[str]:
    """Return the sorted list of families with at least one technique.

    Returns:
        Sorted list of family ids (excludes ``benign``).
    """
    return sorted(f for f, ids in FAMILY_TECHNIQUES.items() if ids)


def available_labels() -> list[str]:
    """Return the sorted list of labels with at least one technique.

    Returns:
        Sorted list of label ids (excludes ``benign``).
    """
    return sorted(lab for lab, ids in LABEL_TECHNIQUES.items() if ids)


def all_techniques() -> list[Technique]:
    """Return every technique in the catalogue, sorted by id.

    Returns:
        List of :class:`Technique`.
    """
    return [_TECHNIQUES[t] for t in sorted(_TECHNIQUES.keys())]


def summarise_mappings(families: Iterable[str]) -> dict[str, list[dict[str, str]]]:
    """Return a JSON-ready mapping table for the given families.

    Args:
        families: Iterable of family ids.

    Returns:
        Mapping ``family -> list of technique dicts``. Unknown families
        appear with an empty list.
    """
    result: dict[str, list[dict[str, str]]] = {}
    for family in families:
        try:
            techniques = techniques_for(family)
        except ExplainError:
            result[family] = []
            continue
        result[family] = [t.as_dict() for t in techniques]
    return result


def tag_mitre_for_row(family: str, label: str = "") -> dict[str, object]:
    """Return a compact dict of technique ids + names for one row.

    Args:
        family: Canonical family id.
        label: Optional canonical label.

    Returns:
        Dict with keys ``family``, ``label``, ``technique_ids``,
        ``technique_names`` and ``tactics``. Always present, even when the
        family is ``benign`` (all lists empty).
    """
    try:
        mapping = map_mitre(family, label)
    except ExplainError:
        mapping = MitreMapping(family=family, label=label)
    return {
        "family": mapping.family,
        "label": mapping.label,
        "technique_ids": list(mapping.technique_ids),
        "technique_names": [t.name for t in mapping.techniques],
        "tactics": list(mapping.tactics),
    }