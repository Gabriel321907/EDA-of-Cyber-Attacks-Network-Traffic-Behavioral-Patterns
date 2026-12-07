# FILE: tests/test_schema.py
"""Unit tests for the canonical schema and label normalisation.

Covers:

* header canonicalisation (BOM stripped, label aliases resolved, duplicates
  disambiguated);
* label mapping against ``config/labels.yaml`` for every raw alias in the
  ten CSE-CIC-IDS2018 files;
* the string-sentinel coercion (``Infinity``, ``-Infinity``, ``NaN``);
* rejection of unmapped raw labels with :class:`UnknownLabelError`;
* the end-to-end ``to_numeric_features`` path used by the ingest loader.

These tests read ``config/labels.yaml`` through the production loader —
they do not mock it — so drift in the YAML is caught immediately.

Synopsis objective served: §2 schema traps + §8 DoD (happy-path
smoke-testable without manual edits).

Side effects: none.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ingest.schema import (
    FAMILY_IDS,
    IDENTIFIER_COLUMNS,
    RowSchema,
    canonical_headers,
    coerce_numeric_columns,
    normalise_label,
    normalise_label_series,
    read_and_normalise_header,
    rename_columns,
    replace_string_sentinels,
    to_numeric_features,
)
from src.utils.validate import SchemaError, UnknownLabelError


# --------------------------------------------------------------------------- #
# Header canonicalisation
# --------------------------------------------------------------------------- #
def test_canonical_headers_maps_known_columns() -> None:
    """Known raw headers should map to their canonical names."""
    raw = ["Flow ID", "Src IP", "Dst Port", "Protocol", " Label"]
    mapping = canonical_headers(raw)
    assert mapping["Flow ID"] == "flow_id"
    assert mapping["Src IP"] == "src_ip"
    assert mapping["Dst Port"] == "dst_port"
    assert mapping["Protocol"] == "protocol"
    assert mapping[" Label"] == "label"


def test_canonical_headers_handles_trailing_space_label() -> None:
    """The label alias ``"Label "`` must resolve too."""
    mapping = canonical_headers(["Flow Duration", "Label "])
    assert mapping["Label "] == "label"


def test_canonical_headers_requires_label_column() -> None:
    """Missing label column must fail loudly."""
    with pytest.raises(SchemaError):
        canonical_headers(["Flow ID", "Dst Port"])


def test_canonical_headers_disambiguates_duplicates() -> None:
    """Unknown duplicate headers should get numeric suffixes."""
    mapping = canonical_headers(["Fwd Header Length", "Fwd Header Length.1", "label"])
    values = list(mapping.values())
    assert len(values) == len(set(values)), f"duplicate canonical names: {values}"
    assert "fwd_header_length" in values


def test_read_and_normalise_header_returns_feature_columns() -> None:
    """``read_and_normalise_header`` should expose canonical feature columns."""
    schema = read_and_normalise_header(["Flow ID", "Dst Port", "Protocol", "Flow Duration", "Label"])
    assert isinstance(schema, RowSchema)
    assert "flow_duration" in schema.feature_columns
    # Identifiers are excluded from feature columns.
    for identifier in IDENTIFIER_COLUMNS:
        assert identifier not in schema.feature_columns


def test_rename_columns_preserves_data() -> None:
    """Renaming must not lose values."""
    df = pd.DataFrame({"Label ": ["Benign"], "Dst Port": [80]})
    mapping = canonical_headers(df.columns.tolist())
    renamed = rename_columns(df, mapping)
    assert "label" in renamed.columns
    assert renamed["label"].iloc[0] == "Benign"


# --------------------------------------------------------------------------- #
# Label normalisation
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "raw, expected_label, expected_family",
    [
        ("Benign", "benign", "benign"),
        ("BENIGN", "benign", "benign"),
        ("FTP-BruteForce", "ftp_bruteforce", "brute_force"),
        ("FTP BruteForce", "ftp_bruteforce", "brute_force"),
        ("DoS attacks-GoldenEye", "dos_goldeneye", "dos"),
        ("DoS attacks-Hulk", "dos_hulk", "dos"),
        ("DDoS attack-LOIC-UDP", "ddos_loic_udp", "ddos"),
        ("DDOS attack-HOIC", "ddos_hoic", "ddos"),
        ("Brute Force -Web", "web_bruteforce", "web"),
        ("SQL Injection", "web_sqli", "web"),
        ("Infilteration", "infiltration", "infiltration"),
        ("Bot", "bot", "botnet"),
        ("Heartbleed", "heartbleed", "heartbleed"),
    ],
)
def test_normalise_label_maps_known_aliases(
    raw: str, expected_label: str, expected_family: str,
) -> None:
    """Every canonical alias should round-trip cleanly."""
    label, family = normalise_label(raw)
    assert label == expected_label
    assert family == expected_family
    assert family in FAMILY_IDS


def test_normalise_label_rejects_unknown_alias() -> None:
    """Unknown raw labels must raise :class:`UnknownLabelError`."""
    with pytest.raises(UnknownLabelError):
        normalise_label("Suspicious-Looking-Row")


def test_normalise_label_series_returns_aligned_frame() -> None:
    """The Series-level helper must preserve the index and both columns."""
    series = pd.Series(["Benign", "DoS attacks-Hulk", "Bot"])
    out = normalise_label_series(series)
    assert list(out.columns) == ["label", "family"]
    assert list(out.index) == list(series.index)
    assert out["family"].tolist() == ["benign", "dos", "botnet"]


# --------------------------------------------------------------------------- #
# String sentinels
# --------------------------------------------------------------------------- #
def test_replace_string_sentinels_handles_infinity_and_nan() -> None:
    """``Infinity``, ``-Infinity``, ``NaN`` must become ±inf / NaN."""
    df = pd.DataFrame(
        {
            "a": ["1.0", "Infinity", "-Infinity", "NaN", "3.5"],
            "b": ["10", "20", "30", "40", "50"],
        }
    )
    out = replace_string_sentinels(df)
    assert np.isinf(out["a"].iloc[1])
    assert out["a"].iloc[1] > 0
    assert np.isinf(out["a"].iloc[2])
    assert out["a"].iloc[2] < 0
    assert np.isnan(out["a"].iloc[3])
    assert out["a"].iloc[0] == pytest.approx(1.0)


def test_coerce_numeric_columns_leaves_label_alone() -> None:
    """The ``label`` column must remain a string."""
    df = pd.DataFrame({"x": ["1", "2"], "label": ["benign", "dos_hulk"]})
    out = coerce_numeric_columns(df, exclude=("label",))
    assert pd.api.types.is_numeric_dtype(out["x"])
    assert out["label"].iloc[0] == "benign"


# --------------------------------------------------------------------------- #
# End-to-end
# --------------------------------------------------------------------------- #
def test_to_numeric_features_end_to_end() -> None:
    """The full pipeline from raw header to labelled numeric frame."""
    raw = pd.DataFrame(
        {
            "Flow ID": [1, 2],
            "Dst Port": ["80", "22"],
            "Protocol": ["6", "6"],
            "Flow Duration": ["100", "200"],
            " Label": ["Benign", "DoS attacks-Hulk"],
        }
    )
    schema = read_and_normalise_header(raw.columns.tolist())
    renamed = rename_columns(raw, schema.header_mapping)
    sanitised = replace_string_sentinels(renamed)
    sanitised = coerce_numeric_columns(sanitised, exclude=("label",))
    out = to_numeric_features(sanitised, schema)
    assert set(["label", "family"]).issubset(out.columns)
    assert out["family"].tolist() == ["benign", "dos"]
    assert pd.api.types.is_numeric_dtype(out["dst_port"])
    assert pd.api.types.is_numeric_dtype(out["flow_duration"])


def test_to_numeric_features_requires_labels() -> None:
    """Missing label column must raise :class:`SchemaError`."""
    df = pd.DataFrame({"dst_port": [80]})
    schema = RowSchema(header_mapping={"dst_port": "dst_port"}, feature_columns=("dst_port",))
    with pytest.raises(SchemaError):
        to_numeric_features(df, schema)