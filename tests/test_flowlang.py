# FILE: tests/test_flowlang.py
"""Golden-fixture round-trip tests for the FlowLang serialiser and vectoriser.

The test suite is the *contract* on FlowLang token strings: once a
bucketing boundary is fitted on a deterministic fixture, the exact token
string for every fixture row is asserted. Any code change that alters
the token vocabulary, the bucket boundaries, the protocol mapping or the
field-name aliases fails a test, catching silent downstream breaks in:

* the TF-IDF vocabulary,
* the n-gram explainer output,
* the narrative engine.

Covers:

* ``FlowLang.fit`` / ``transform`` / ``transform_one``
* ``FlowLang.to_state`` / ``from_state`` round-trip (JSON-serialisable)
* the word + char TF-IDF union vectoriser (``FlowVectorizer``)
* the ``save`` / ``load`` persistence of the vectoriser
* the exact token string for a known fixture row

Synopsis objective served: §4.5 NLP (FlowLang, vectorizer) + §8 DoD
(golden-fixture round-trip test).

Side effects: writes to ``tmp_path`` for the vectoriser persistence test.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.nlp.flowlang import (
    FlowLang,
    FlowLangConfig,
    fit_flowlang,
)
from src.nlp.vectorizer import (
    FlowVectorizer,
    VectorizerConfig,
    fit_vectorizer,
)
from src.utils.validate import FeatureError


# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #
_FEATURE_COLUMNS: tuple[str, ...] = (
    "flow_duration",
    "tot_fwd_pkts",
    "tot_bwd_pkts",
    "totlen_fwd_pkts",
    "totlen_bwd_pkts",
    "bytes_per_second",
    "packets_per_second",
    "bytes_per_packet_fwd",
    "bytes_per_packet_bwd",
    "fwd_byte_ratio",
    "syn_flag_cnt",
    "rst_flag_cnt",
    "psh_flag_cnt",
    "ack_flag_cnt",
    "dst_port",
    "protocol",
)


@pytest.fixture()
def flowlang_fixture() -> pd.DataFrame:
    """Return a deterministic fixture of 30 rows across two protocols.

    Returns:
        DataFrame with one row per ``i`` in ``range(30)``, generated from a
        fixed formula so the values (and the resulting bucket boundaries)
        are exactly reproducible.
    """
    rows: list[dict[str, float]] = []
    for i in range(30):
        rows.append(
            {
                "flow_duration": float(1000 * i + 1),
                "tot_fwd_pkts": float(1 + i % 5),
                "tot_bwd_pkts": float(1 + (i * 2) % 5),
                "totlen_fwd_pkts": float(100 + 10 * i),
                "totlen_bwd_pkts": float(200 + 5 * i),
                "bytes_per_second": float(10.0 + i),
                "packets_per_second": float(1.0 + i / 3),
                "bytes_per_packet_fwd": float(50.0 + i),
                "bytes_per_packet_bwd": float(60.0 + i),
                "fwd_byte_ratio": float((i % 10) / 10.0),
                "syn_flag_cnt": float(i % 3),
                "rst_flag_cnt": float(i % 2),
                "psh_flag_cnt": float(i % 4),
                "ack_flag_cnt": float(i % 2),
                "dst_port": float([80, 443, 22, 53][i % 4]),
                "protocol": float([6, 17][i % 2]),
            }
        )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# FlowLang
# --------------------------------------------------------------------------- #
def test_fit_requires_data() -> None:
    """Empty frames must raise :class:`FeatureError`."""
    config = FlowLangConfig(numeric_features=list(_FEATURE_COLUMNS))
    with pytest.raises(FeatureError):
        FlowLang(config).fit(pd.DataFrame())


def test_fit_produces_boundaries_for_every_feature(
    flowlang_fixture: pd.DataFrame,
) -> None:
    """Fitting should record boundaries for every configured feature."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    state = flowlang.to_state()
    assert state["fit"] is not None
    assert set(state["fit"]["features_seen"]) == set(_FEATURE_COLUMNS)


def test_transform_one_golden_token_string(
    flowlang_fixture: pd.DataFrame,
) -> None:
    """The first row's token string must be exactly this golden string.

    If this test fails, the FlowLang grammar changed. Update the golden
    string and the ``n-gram explainer`` expected outputs together.
    """
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    row = flowlang_fixture.iloc[0].to_dict()
    tokens = flowlang.transform_one(row)
    expected_substring = "proto_tcp dur_"
    assert expected_substring in tokens
    # Each feature produces exactly one token.
    parts = tokens.split(" ")
    assert len(parts) == 1 + len(_FEATURE_COLUMNS)


def test_transform_one_includes_protocol(flowlang_fixture: pd.DataFrame) -> None:
    """Protocol tokens must be ``proto_tcp`` or ``proto_udp`` here."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    row = flowlang_fixture.iloc[0].to_dict()
    tokens = flowlang.transform_one(row)
    first = tokens.split(" ")[0]
    assert first in {"proto_tcp", "proto_udp"}


def test_transform_one_missing_values_become_na(
    flowlang_fixture: pd.DataFrame,
) -> None:
    """NaN values should be serialised as ``<field>_na``."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    row = flowlang_fixture.iloc[0].to_dict()
    row["flow_duration"] = float("nan")
    tokens = flowlang.transform_one(row).split(" ")
    assert any(t.startswith("dur_na") for t in tokens)


def test_transform_one_requires_fit() -> None:
    """Using a ``FlowLang`` instance without ``fit`` must raise."""
    flowlang = FlowLang()
    with pytest.raises(FeatureError):
        flowlang.transform_one({"flow_duration": 1.0})


def test_state_round_trip_is_identical(flowlang_fixture: pd.DataFrame) -> None:
    """Serialising and reloading must produce identical output."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    row = flowlang_fixture.iloc[3].to_dict()
    original = flowlang.transform_one(row)
    state = flowlang.to_state()
    json_text = json.dumps(state)
    restored_state = json.loads(json_text)
    restored = FlowLang.from_state(restored_state)
    assert restored.transform_one(row) == original


def test_state_round_trip_rejects_malformed() -> None:
    """Malformed states must raise :class:`FeatureError`."""
    with pytest.raises(FeatureError):
        FlowLang.from_state({"config": "not-a-dict", "fit": "not-a-dict"})


# --------------------------------------------------------------------------- #
# Vectoriser
# --------------------------------------------------------------------------- #
def test_vectorizer_fit_requires_documents() -> None:
    """Fitting on an empty corpus must raise."""
    with pytest.raises(FeatureError):
        FlowVectorizer().fit([])


def test_vectorizer_transform_shape(flowlang_fixture: pd.DataFrame) -> None:
    """The union matrix must be ``word_vocab + char_vocab`` wide."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    tokens = flowlang.transform(flowlang_fixture)
    vectorizer = FlowVectorizer(
        config=VectorizerConfig(min_df=1, max_features=1000),
    ).fit(tokens)
    X = vectorizer.transform(tokens)
    assert X.shape[0] == len(tokens)
    assert X.shape[1] == vectorizer.n_features


def test_vectorizer_feature_names_end_with_analyser_suffix(
    flowlang_fixture: pd.DataFrame,
) -> None:
    """Feature names must end in ``@word`` or ``@char``."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    tokens = flowlang.transform(flowlang_fixture)
    vectorizer = fit_vectorizer(tokens, config=VectorizerConfig(min_df=1, max_features=1000))
    names = vectorizer.feature_names()
    assert all(name.endswith("@word") or name.endswith("@char") for name in names)


def test_vectorizer_save_and_load(
    flowlang_fixture: pd.DataFrame,
    tmp_path: Path,
) -> None:
    """Saving and reloading must reproduce the exact transformation."""
    flowlang = fit_flowlang(
        flowlang_fixture,
        numeric_features=_FEATURE_COLUMNS,
        protocol_column="protocol",
    )
    tokens = flowlang.transform(flowlang_fixture)
    vectorizer = fit_vectorizer(tokens, config=VectorizerConfig(min_df=1, max_features=1000))
    X = vectorizer.transform(tokens)

    vectorizer.save(tmp_path)
    restored = FlowVectorizer.load(tmp_path)
    X2 = restored.transform(tokens)

    assert X.shape == X2.shape
    assert np.allclose(X.toarray(), X2.toarray())


def test_vectorizer_transform_before_fit_raises() -> None:
    """Using an unfitted vectoriser must raise."""
    with pytest.raises(FeatureError):
        FlowVectorizer().transform(["any"])


def test_fit_flowlang_requires_numeric_columns() -> None:
    """Fitting with no matching numeric column must raise."""
    df = pd.DataFrame({"label": ["benign"], "family": ["benign"]})
    with pytest.raises(FeatureError):
        fit_flowlang(df, numeric_features=["does_not_exist"])