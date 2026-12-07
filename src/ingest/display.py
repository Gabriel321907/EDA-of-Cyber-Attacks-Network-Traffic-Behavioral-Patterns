# FILE: src/ingest/display.py
"""Human-readable display names for canonical columns and packet verdicts.

Two responsibilities:

1. **Column display names** — map every canonical snake_case feature
   (e.g. ``tot_fwd_pkts``) to a professional, human-readable label
   (e.g. ``Fwd Packets (total)``). Used by the dashboard's column
   selectors, tooltips, legends, and the PDF report.

2. **Packet verdict labels** — given a canonical label + family and a
   hybrid verdict, produce a short, tag-like string such as
   ``ddos-pkt``, ``benign-pkt`` or ``web-xss-malicious-pkt``. This is the
   label the Prediction Console and Live Monitor show for each flow, per
   ADR-006.

Synopsis objective served: presentation layer (§4.13 dashboard), plus
user requirement "packets names … change the name of the packets as
ddos-pkts". See DECISIONS.md (ADR-001 and ADR-006).

Side effects: none.
"""

from __future__ import annotations

import re
from typing import Final

# --------------------------------------------------------------------------- #
# Column display names
# --------------------------------------------------------------------------- #
DISPLAY_NAMES: Final[dict[str, str]] = {
    # --- targets / metadata ----------------------------------------------- #
    "label": "Canonical Label",
    "family": "Attack Family",
    "timestamp": "Timestamp (UTC)",
    "flow_id": "Flow Identifier",
    "src_ip": "Source IP",
    "src_port": "Source Port",
    "dst_ip": "Destination IP",
    "dst_port": "Destination Port",
    "protocol": "Protocol",
    # --- durations -------------------------------------------------------- #
    "flow_duration": "Flow Duration (µs)",
    "fwd_iat_tot": "Total Fwd Inter-Arrival Time",
    "bwd_iat_tot": "Total Bwd Inter-Arrival Time",
    # --- packet & byte counts -------------------------------------------- #
    "tot_fwd_pkts": "Forward Packets (total)",
    "tot_bwd_pkts": "Backward Packets (total)",
    "totlen_fwd_pkts": "Forward Payload (total)",
    "totlen_bwd_pkts": "Backward Payload (total)",
    # --- rates ------------------------------------------------------------ #
    "flow_byts_s": "Flow Bytes / sec",
    "flow_pkts_s": "Flow Packets / sec",
    # --- flags ------------------------------------------------------------ #
    "syn_flag_cnt": "SYN Flags",
    "fin_flag_cnt": "FIN Flags",
    "rst_flag_cnt": "RST Flags",
    "psh_flag_cnt": "PSH Flags",
    "ack_flag_cnt": "ACK Flags",
    "urg_flag_cnt": "URG Flags",
    "ece_flag_cnt": "ECE Flags",
    "cwr_flag_cnt": "CWR Flags",
    # --- outlier columns -------------------------------------------------- #
    "iforest_score": "Isolation-Forest Anomaly Score",
}

_PREFIX_DISPLAY: Final[dict[str, str]] = {
    "iqr_outlier_": "IQR Outlier — ",
}

# --------------------------------------------------------------------------- #
# Family display names (short tags used in packet labels)
# --------------------------------------------------------------------------- #
FAMILY_TAG: Final[dict[str, str]] = {
    "benign": "benign",
    "brute_force": "bruteforce",
    "dos": "dos",
    "ddos": "ddos",
    "web": "web",
    "infiltration": "infiltration",
    "botnet": "botnet",
    "heartbleed": "heartbleed",
}

FAMILY_DISPLAY: Final[dict[str, str]] = {
    "benign": "Benign Traffic",
    "brute_force": "Brute Force",
    "dos": "Denial of Service",
    "ddos": "Distributed DoS",
    "web": "Web Attacks",
    "infiltration": "Infiltration",
    "botnet": "Botnet",
    "heartbleed": "Heartbleed",
}


# --------------------------------------------------------------------------- #
# Column humaniser
# --------------------------------------------------------------------------- #
def humanize_column(column: str) -> str:
    """Return a human-readable label for a canonical column id.

    Args:
        column: Canonical snake_case column identifier.

    Returns:
        Display name from :data:`DISPLAY_NAMES`, an ``IQR Outlier — ...``
        label for outlier columns, or a title-cased fallback.
    """
    if column in DISPLAY_NAMES:
        return DISPLAY_NAMES[column]
    for prefix, display_prefix in _PREFIX_DISPLAY.items():
        if column.startswith(prefix):
            tail = column[len(prefix):]
            return f"{display_prefix}{humanize_column(tail)}"
    return _fallback_title(column)


def _fallback_title(token: str) -> str:
    """Title-case an unknown identifier for safe display.

    Args:
        token: Raw identifier.

    Returns:
        Tokens separated by spaces and title-cased, e.g.
        ``fwd_pkt_len_max`` → ``Fwd Pkt Len Max``.
    """
    parts = re.split(r"[_\s]+", token.strip())
    return " ".join(p.capitalize() for p in parts if p)


def humanize_columns(columns: list[str]) -> dict[str, str]:
    """Return a mapping ``canonical -> display`` for every column.

    Args:
        columns: Iterable of canonical column ids.

    Returns:
        Mapping suitable for direct use as a pandas ``rename`` argument or
        for building a dashboard column-selector.
    """
    return {c: humanize_column(c) for c in columns}


# --------------------------------------------------------------------------- #
# Family display
# --------------------------------------------------------------------------- #
def family_display(family: str) -> str:
    """Return the human-readable name for a family id.

    Args:
        family: Family id (``benign``, ``ddos``, etc.).

    Returns:
        Display string; falls back to :func:`_fallback_title` if unknown.
    """
    return FAMILY_DISPLAY.get(family, _fallback_title(family))


def family_tag(family: str) -> str:
    """Return the short tag used inside packet labels.

    Args:
        family: Family id.

    Returns:
        Lower-case short tag (e.g. ``bruteforce``); falls back to the
        family id itself for unknown families.
    """
    return FAMILY_TAG.get(family, family)


# --------------------------------------------------------------------------- #
# Packet verdict labels
# --------------------------------------------------------------------------- #
_VERDICT_SUFFIX: Final[dict[str, str]] = {
    "BENIGN": "",
    "SUSPICIOUS": "-suspicious",
    "MALICIOUS": "-malicious",
}

_VALID_VERDICTS: Final[frozenset[str]] = frozenset(_VERDICT_SUFFIX.keys())


def _validate_verdict(verdict: str) -> str:
    """Normalise and validate a hybrid verdict string.

    Args:
        verdict: One of ``BENIGN``, ``SUSPICIOUS``, ``MALICIOUS`` (any case).

    Returns:
        Upper-case verdict.

    Raises:
        ValueError: If the verdict is not a recognised value.
    """
    upper = str(verdict).strip().upper()
    if upper not in _VALID_VERDICTS:
        raise ValueError(
            f"unknown verdict {verdict!r}; expected one of {sorted(_VALID_VERDICTS)}"
        )
    return upper


def packet_label(family: str,
                 label: str | None = None,
                 verdict: str = "BENIGN") -> str:
    """Build the short tag used to label a classified flow.

    Examples:
        >>> packet_label("ddos", "ddos_hoic", "MALICIOUS")
        'ddos-malicious-pkt'
        >>> packet_label("benign", "benign", "BENIGN")
        'benign-pkt'
        >>> packet_label("web", "web_xss", "SUSPICIOUS")
        'web-xss-suspicious-pkt'

    Args:
        family: Canonical family id.
        label: Optional canonical label. When provided and it differs from
            the family tag, it is appended after the family tag (e.g.
            ``web_xss`` → ``web-xss``). ``None`` uses only the family tag.
        verdict: Hybrid verdict (``BENIGN`` / ``SUSPICIOUS`` / ``MALICIOUS``).

    Returns:
        A short, hyphen-separated tag ending in ``-pkt``.

    Raises:
        ValueError: If ``verdict`` is not recognised.
    """
    v = _validate_verdict(verdict)
    tag_parts: list[str] = [family_tag(family)]
    if label and label != family:
        normalised = label.lower().replace("_", "-")
        family_tag_prefix = family_tag(family)
        if normalised.startswith(f"{family_tag_prefix}-"):
            remainder = normalised[len(family_tag_prefix) + 1 :]
            if remainder:
                tag_parts.append(remainder)
        elif normalised != family_tag_prefix:
            tag_parts.append(normalised)
    base = "-".join(tag_parts)
    suffix = _VERDICT_SUFFIX[v]
    return f"{base}{suffix}-pkt"


def humanize_frame_columns(columns: list[str]) -> dict[str, str]:
    """Alias for :func:`humanize_columns` with a DataFrame-friendly name.

    Args:
        columns: Canonical column ids.

    Returns:
        Mapping ``canonical -> display``.
    """
    return humanize_columns(columns)