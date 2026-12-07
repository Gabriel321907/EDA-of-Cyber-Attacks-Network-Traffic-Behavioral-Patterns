# FILE: tests/test_display.py
"""Unit tests for the presentation-only display layer.

Covers :mod:`src.ingest.display`:

* canonical column names map to professional display names;
* unknown columns fall back to a title-cased identifier;
* IQR outlier prefixes compose correctly (``iqr_outlier_x`` →
  ``IQR Outlier — X``);
* the family tag list is stable;
* ``packet_label`` produces the documented format
  ``<family>[-<label>][-<verdict>]-pkt`` and validates the verdict.

Also asserts the invariant that every family id in
``src.ingest.schema.FAMILY_IDS`` has a display name and a family tag
(so new families cannot be added without touching the presentation
layer).

Synopsis objective served: user requirement "change the name of the
packets as ddos-pkts"; ADR-006 (packet label format).

Side effects: none.
"""

from __future__ import annotations

import pytest

from src.ingest.display import (
    DISPLAY_NAMES,
    FAMILY_DISPLAY,
    FAMILY_TAG,
    family_display,
    family_tag,
    humanize_columns,
    humanize_frame_columns,
    packet_label,
)
from src.ingest.schema import FAMILY_IDS


# --------------------------------------------------------------------------- #
# Column humanisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "canonical, expected",
    [
        ("label", "Canonical Label"),
        ("family", "Attack Family"),
        ("flow_duration", "Flow Duration (µs)"),
        ("tot_fwd_pkts", "Forward Packets (total)"),
        ("totlen_bwd_pkts", "Backward Payload (total)"),
        ("syn_flag_cnt", "SYN Flags"),
    ],
)
def test_humanize_known_columns(canonical: str, expected: str) -> None:
    """Known canonical columns must map to their display name."""
    from src.ingest.display import humanize_column

    assert humanize_column(canonical) == expected


def test_humanize_unknown_column_uses_title_case() -> None:
    """An unknown identifier should be title-cased with spaces."""
    from src.ingest.display import humanize_column

    assert humanize_column("fwd_pkt_len_max") == "Fwd Pkt Len Max"


def test_humanize_iqr_prefix_composes() -> None:
    """``iqr_outlier_<feature>`` should compose with the feature's name."""
    from src.ingest.display import humanize_column

    assert humanize_column("iqr_outlier_flow_duration") == (
        "IQR Outlier — Flow Duration (µs)"
    )


def test_humanize_columns_is_total_on_empty_input() -> None:
    """An empty column list must map to an empty dict."""
    assert humanize_columns([]) == {}


def test_humanize_frame_columns_aliases_humanize_columns() -> None:
    """The two helpers must produce identical output."""
    cols = ["label", "flow_duration", "unknown_col"]
    assert humanize_frame_columns(cols) == humanize_columns(cols)


# --------------------------------------------------------------------------- #
# Family display
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("family", list(FAMILY_IDS))
def test_family_display_covers_every_family(family: str) -> None:
    """Every canonical family must have a human display string."""
    assert family in FAMILY_DISPLAY
    assert family_display(family)


@pytest.mark.parametrize("family", list(FAMILY_IDS))
def test_family_tag_covers_every_family(family: str) -> None:
    """Every canonical family must have a short tag."""
    assert family in FAMILY_TAG
    assert family_tag(family)


def test_family_display_fallback() -> None:
    """Unknown families should be title-cased, not crash."""
    assert family_display("new_family") == "New Family"


def test_family_tag_fallback() -> None:
    """Unknown families should return the family id itself as a tag."""
    assert family_tag("new_family") == "new_family"


# --------------------------------------------------------------------------- #
# Packet labels
# --------------------------------------------------------------------------- #
def test_packet_label_benign() -> None:
    """Benign verdict should have no verdict suffix."""
    assert packet_label("benign", "benign", "BENIGN") == "benign-pkt"


def test_packet_label_malicious_ddos() -> None:
    """DDoS malicious should be ``ddos-malicious-pkt``."""
    assert packet_label("ddos", "ddos_hoic", "MALICIOUS") == "ddos-malicious-pkt"


def test_packet_label_suspicious_web_xss() -> None:
    """Web XSS with a suspicious verdict should include all parts."""
    assert packet_label("web", "web_xss", "SUSPICIOUS") == "web-xss-suspicious-pkt"


def test_packet_label_verdict_is_case_insensitive() -> None:
    """The verdict argument should accept lower case."""
    assert packet_label("dos", "dos_hulk", "malicious") == "dos-malicious-pkt"


def test_packet_label_rejects_unknown_verdict() -> None:
    """An unknown verdict string must raise ``ValueError``."""
    with pytest.raises(ValueError):
        packet_label("dos", "dos_hulk", "PROBABLY")


def test_packet_label_without_label_argument_uses_family() -> None:
    """When ``label`` is ``None`` the family tag alone is used."""
    assert packet_label("brute_force", None, "SUSPICIOUS") == "bruteforce-suspicious-pkt"


def test_packet_label_strips_family_prefix_from_label() -> None:
    """A label that already starts with the family tag must not duplicate it."""
    assert packet_label("web", "web_bruteforce", "MALICIOUS") == "web-bruteforce-malicious-pkt"


def test_display_names_contains_known_keys() -> None:
    """A tiny sanity check on the static mapping."""
    assert "flow_duration" in DISPLAY_NAMES
    assert "label" in DISPLAY_NAMES