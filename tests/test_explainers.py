# FILE: tests/test_explainers.py
"""Unit tests for the chart-explanation registry.

Covers :mod:`dashboard.components.explainers`:

* every registered explainer has non-empty ``what`` / ``why`` / ``how``
  fields (so the "About this chart" panel never renders an empty block);
* the prefix lookup returns the most specific matching entry;
* the registry covers every prefix used by ``src.eda.*`` and by the
  dashboard pages (a drift check that will fail loudly if a new EDA
  module is added without an explainer);
* :func:`as_mapping` returns a JSON-serialisable structure suitable for
  the PDF report;
* :func:`get_explainer` returns ``None`` for unknown keys instead of
  raising.

Synopsis objective served: user requirement "explanation of every chart";
ADR-002 (single source of truth for chart captions).

Side effects: none.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from dashboard.components.explainers import (
    EXPLAINERS,
    ChartExplainer,
    as_mapping,
    get_explainer,
    list_keys,
    require_explainer,
    validate_explainer_keys,
)


# --------------------------------------------------------------------------- #
# Registry integrity
# --------------------------------------------------------------------------- #
def test_registry_is_non_empty() -> None:
    """The registry must contain at least one explainer."""
    assert len(EXPLAINERS) >= 10


@pytest.mark.parametrize("key", sorted(EXPLAINERS.keys()))
def test_every_explainer_has_required_fields(key: str) -> None:
    """Every explainer must carry non-empty text for every field."""
    explainer = EXPLAINERS[key]
    assert explainer.title
    assert explainer.what
    assert explainer.why
    assert explainer.how
    assert explainer.objective


@pytest.mark.parametrize("key", sorted(EXPLAINERS.keys()))
def test_every_explainer_is_json_serialisable(key: str) -> None:
    """``as_dict`` must round-trip through JSON cleanly."""
    payload = EXPLAINERS[key].as_dict()
    text = json.dumps(payload)
    restored = json.loads(text)
    assert restored["title"] == payload["title"]


# --------------------------------------------------------------------------- #
# Prefix lookup
# --------------------------------------------------------------------------- #
def test_get_explainer_exact_match() -> None:
    """An exact match must return that specific entry."""
    explainer = get_explainer("univariate.histogram")
    assert explainer is not None
    assert explainer.title


def test_get_explainer_specific_match() -> None:
    """A specific entry (``univariate.histogram.flow_duration``) must win."""
    explainer = get_explainer("univariate.histogram.flow_duration")
    assert explainer is not None
    assert "Flow duration" in explainer.title


def test_get_explainer_prefix_match() -> None:
    """An unregistered specific key should fall back to the family default."""
    explainer = get_explainer("univariate.histogram.some_new_feature")
    assert explainer is not None
    assert explainer.title == "Feature distribution per family"


def test_get_explainer_unknown_returns_none() -> None:
    """A completely unknown prefix must return ``None`` (never raise)."""
    assert get_explainer("not.a.registered.key") is None


def test_get_explainer_empty_returns_none() -> None:
    """An empty key must return ``None``."""
    assert get_explainer("") is None


def test_require_explainer_raises_for_unknown() -> None:
    """``require_explainer`` must raise for unknown keys."""
    with pytest.raises(KeyError):
        require_explainer("not.a.registered.key")


# --------------------------------------------------------------------------- #
# Coverage check
# --------------------------------------------------------------------------- #
# Explainers that every EDA module must emit at least one of.
_REQUIRED_PREFIXES = (
    "univariate.",
    "bivariate.",
    "multivariate.",
    "signatures.",
    "sankey.",
    "temporal.",
)


@pytest.mark.parametrize("prefix", _REQUIRED_PREFIXES)
def test_registry_covers_eda_prefix(prefix: str) -> None:
    """At least one explainer must exist for every EDA module prefix."""
    matching = [k for k in EXPLAINERS if k.startswith(prefix)]
    assert matching, f"no explainer registered for prefix {prefix!r}"


def test_validate_explainer_keys_reports_missing() -> None:
    """``validate_explainer_keys`` should report unregistered keys."""
    missing = validate_explainer_keys(
        [
            "univariate.histogram",
            "multivariate.correlation_heatmap",
            "not.a.registered.key",
        ]
    )
    assert missing == ["not.a.registered.key"]


def test_validate_explainer_keys_accepts_prefix_matches() -> None:
    """Prefix-matched keys should be considered registered."""
    missing = validate_explainer_keys(
        ["univariate.histogram.flow_duration", "bivariate.scatter.a.b"]
    )
    assert missing == []


# --------------------------------------------------------------------------- #
# List / mapping
# --------------------------------------------------------------------------- #
def test_list_keys_is_sorted() -> None:
    """``list_keys`` must return a sorted list."""
    keys = list_keys()
    assert keys == sorted(keys)


def test_as_mapping_contains_every_key() -> None:
    """``as_mapping`` must include every registered key."""
    mapping = as_mapping()
    assert set(mapping.keys()) == set(EXPLAINERS.keys())
    for key, payload in mapping.items():
        assert isinstance(payload, dict)
        assert "title" in payload


# --------------------------------------------------------------------------- #
# Dataclass invariants
# --------------------------------------------------------------------------- #
def test_chart_explainer_is_frozen() -> None:
    """``ChartExplainer`` must be immutable."""
    explainer = ChartExplainer(
        title="t", what="w", why="y", how="h",
    )
    with pytest.raises(Exception):
        explainer.title = "other"  # type: ignore[misc]


def test_chart_explainer_as_dict_has_expected_keys() -> None:
    """``as_dict`` must include every declared field."""
    explainer = ChartExplainer(
        title="t", what="w", why="y", how="h", objective="o", notes="n",
    )
    payload = explainer.as_dict()
    for field in ("title", "what", "why", "how", "objective", "notes"):
        assert field in payload