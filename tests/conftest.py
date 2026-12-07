# FILE: tests/conftest.py
"""Shared pytest fixtures for the CybersecurityEDA test suite.

Provides:

* path fixtures that isolate tests from the real repository state
  (``tmp_repo``, ``tmp_artifacts``);
* a synthetic sample dataset that mimics the canonical column set and
  family labels — small enough to run in CI but statistically faithful
  enough that the model smoke tests exercise every code path;
* a family fixture and a manifest fixture;
* a FastAPI test client that runs with a mocked ``AppState`` so
  ``tests/test_api.py`` does not need any trained artifacts;
* the seed fixture that guarantees determinism.

Every fixture is scoped to ``function`` (or ``session`` where explicitly
noted) and is fully typed. Fixtures never write outside the pytest
``tmp_path`` unless they explicitly target a scratch directory under it.

Synopsis objective served: §8 DoD (happy-path smoke-testable without
manual edits) + reproducibility of the test suite.

Side effects: creates temporary files under ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd
import pytest


# --------------------------------------------------------------------------- #
# Determinism
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def _seed_everything() -> Iterator[None]:
    """Seed every RNG for every test.

    Yields:
        ``None``. The fixture is intentionally side-effect-only and resets
        RNG state for the test that consumes it.
    """
    from src.utils.seed import set_global_seed

    set_global_seed(1337)
    yield
    # No teardown needed; each test starts by re-seeding.


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
@pytest.fixture()
def tmp_repo(tmp_path: Path) -> Path:
    """Return a temporary repository root with the standard tree.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        Root of the temporary repository.
    """
    root = tmp_path / "repo"
    for sub in (
        "config",
        "data/raw",
        "data/samples",
        "data/interim",
        "data/processed",
        "artifacts/figures",
        "artifacts/reports",
        "artifacts/models",
        "artifacts/features",
        "artifacts/explain",
        "artifacts/logs",
        "src",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


@pytest.fixture()
def tmp_artifacts(tmp_path: Path) -> Path:
    """Return a temporary artifacts directory.

    Args:
        tmp_path: Pytest-provided temporary directory.

    Returns:
        Path to the temporary artifacts root.
    """
    root = tmp_path / "artifacts"
    for sub in (
        "figures",
        "reports",
        "models",
        "features",
        "explain",
        "logs",
    ):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


# --------------------------------------------------------------------------- #
# Families / labels
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="session")
def families() -> list[str]:
    """Return the canonical family list.

    Returns:
        Sorted family ids.
    """
    return [
        "benign",
        "botnet",
        "brute_force",
        "ddos",
        "dos",
        "heartbleed",
        "infiltration",
        "web",
    ]


@pytest.fixture(scope="session")
def canonical_labels() -> list[str]:
    """Return a compact canonical label list for tests.

    Returns:
        List of canonical label ids.
    """
    return [
        "benign",
        "ftp_bruteforce",
        "ssh_bruteforce",
        "dos_goldeneye",
        "dos_hulk",
        "ddos_hoic",
        "web_xss",
        "infiltration",
        "botnet",
        "heartbleed",
    ]


# --------------------------------------------------------------------------- #
# Synthetic dataset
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
    "total_bytes",
    "total_packets",
    "dst_port",
    "protocol",
)


@pytest.fixture()
def synthetic_frame(canonical_labels: list[str]) -> pd.DataFrame:
    """Return a small but statistically faithful flow DataFrame.

    Args:
        canonical_labels: The labels to sample from.

    Returns:
        A DataFrame with one row per label × 40 samples, containing the
        canonical feature columns plus ``label`` and ``family``.
    """
    rng = np.random.default_rng(1337)
    label_family = {
        "benign": "benign",
        "ftp_bruteforce": "brute_force",
        "ssh_bruteforce": "brute_force",
        "dos_goldeneye": "dos",
        "dos_hulk": "dos",
        "ddos_hoic": "ddos",
        "web_xss": "web",
        "infiltration": "infiltration",
        "botnet": "botnet",
        "heartbleed": "heartbleed",
    }
    rows: list[dict[str, Any]] = []
    for label in canonical_labels:
        for _ in range(40):
            row: dict[str, Any] = {"label": label, "family": label_family[label]}
            for column in _FEATURE_COLUMNS:
                if column == "dst_port":
                    row[column] = float(rng.choice([22, 53, 80, 443, 8080, 21]))
                elif column == "protocol":
                    row[column] = float(rng.choice([6, 17]))
                else:
                    row[column] = float(abs(rng.normal(loc=1_000, scale=500)))
            rows.append(row)
    return pd.DataFrame(rows)


@pytest.fixture()
def synthetic_train_val(synthetic_frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split ``synthetic_frame`` into train and validation frames.

    Args:
        synthetic_frame: The synthetic dataset.

    Returns:
        Tuple ``(train, val)`` with 80/20 stratified split.
    """
    from sklearn.model_selection import train_test_split

    train, val = train_test_split(
        synthetic_frame,
        test_size=0.2,
        stratify=synthetic_frame["label"],
        random_state=1337,
    )
    return train.reset_index(drop=True), val.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Manifest / audit
# --------------------------------------------------------------------------- #
@pytest.fixture()
def synthetic_manifest(tmp_artifacts: Path) -> dict[str, Any]:
    """Return a synthetic manifest payload.

    Args:
        tmp_artifacts: Temporary artifacts directory (unused; kept to
            allow tests to override).

    Returns:
        A dict mimicking the real manifest, with all ten files and two
        families per file.
    """
    files = [
        {
            "basename": f"file_{i:02d}.csv",
            "path": f"data/raw/file_{i:02d}.csv",
            "scenarios": "synthetic",
            "rows_total": 1_000,
            "rows_kept": 800,
            "rows_rejected": 200,
            "sha256": f"{i:064x}",
            "family_counts": {"benign": 400, "dos": 400},
            "label_counts": {"benign": 400, "dos_hulk": 400},
            "sample_path": f"data/samples/file_{i:02d}.parquet",
            "per_file_cap": 800,
            "elapsed_seconds": 0.5,
        }
        for i in range(10)
    ]
    return {
        "version": 2,
        "generated_at": "2024-01-01T00:00:00Z",
        "seed": 1337,
        "per_file_cap": 800,
        "git": {"commit": "deadbeef", "branch": "main"},
        "files": files,
        "totals": {
            "rows_total": 10_000,
            "rows_kept": 8_000,
            "rows_rejected": 2_000,
        },
    }


# --------------------------------------------------------------------------- #
# FastAPI test client
# --------------------------------------------------------------------------- #
@pytest.fixture()
def mock_app_state(synthetic_frame: pd.DataFrame, canonical_labels: list[str]) -> Any:
    """Return a warmed :class:`AppState` populated with dummy models.

    The state satisfies the ``warm`` property (models are set) but the
    underlying estimators are lightweight stubs that return fixed
    probabilities so the API contract tests do not depend on real
    training. This keeps ``tests/test_api.py`` fast and self-contained.

    Args:
        synthetic_frame: The synthetic dataset (used for feature list).
        canonical_labels: The class list.

    Returns:
        A populated :class:`api.deps.AppState`.
    """
    from api.deps import AppState

    class _StubProba:
        classes = list(canonical_labels)

        def predict_proba(self, X):
            n = len(X)
            proba = np.full((n, len(self.classes)), 1.0 / len(self.classes))
            return proba

    class _StubNLP:
        class _Classifier:
            classes = list(canonical_labels)
            label_to_family = {c: "benign" for c in canonical_labels}

            def predict(self, X):
                n = X.shape[0]
                return type("Pred", (), {
                    "labels": ["benign"] * n,
                    "families": ["benign"] * n,
                    "probabilities": np.full((n, len(canonical_labels)), 1.0 / len(canonical_labels)),
                    "classes": list(canonical_labels),
                    "confidence": np.full(n, 1.0 / len(canonical_labels)),
                })()

        class _Vectorizer:
            def transform(self, tokens):
                import scipy.sparse as sp
                return sp.csr_matrix(np.ones((len(tokens), 4)))

        class _FlowLang:
            def transform(self, frame):
                return ["stub"] * len(frame)

        classifier = _Classifier()
        vectorizer = _Vectorizer()
        flowlang = _FlowLang()

    state = AppState(
        feature_version="0.1.0",
        feature_list=list(_FEATURE_COLUMNS),
        nlp=_StubNLP(),
        deep=None,
        ann_backend="sklearn",
        ann=type("_StubANN", (), {
            "model": _StubProba(),
            "backend": "sklearn",
            "model_dir": "artifacts/models/ann/sklearn/0.1.0",
        })(),
        rules=__import__("src.hybrid.rules", fromlist=["build_default_ruleset"]).build_default_ruleset(),
        anomaly_scorer=__import__("src.hybrid.anomaly", fromlist=["NullScorer"]).NullScorer(),
    )
    return state


@pytest.fixture()
def api_client(mock_app_state: Any) -> Iterator[Any]:
    """Return a ``fastapi.testclient.TestClient`` with the mocked state.

    Args:
        mock_app_state: The warmed AppState override.

    Yields:
        A configured :class:`fastapi.testclient.TestClient`.
    """
    from fastapi.testclient import TestClient

    from api import deps
    from api.main import create_app

    app = create_app()
    # Bypass the real startup warmup and inject the mock.
    app.dependency_overrides[deps.get_state] = lambda: mock_app_state
    # Override the warm/feature dependencies to use the mock too.
    app.dependency_overrides[deps.require_warm] = lambda: mock_app_state
    app.dependency_overrides[deps.require_features] = lambda: list(mock_app_state.feature_list)

    # Disable the real warmup to avoid touching disk.
    deps.warmup = lambda: mock_app_state  # type: ignore[assignment]

    with TestClient(app) as client:
        yield client


# --------------------------------------------------------------------------- #
# Misc
# --------------------------------------------------------------------------- #
@pytest.fixture()
def empty_frame() -> pd.DataFrame:
    """Return a completely empty DataFrame with feature columns.

    Returns:
        Empty DataFrame.
    """
    return pd.DataFrame(columns=list(_FEATURE_COLUMNS) + ["label", "family"])


@pytest.fixture()
def write_json_fixture(tmp_path: Path) -> Any:
    """Return a helper that writes a JSON file and returns its path.

    Args:
        tmp_path: Pytest-provided temp directory.

    Returns:
        Callable ``(name, payload) -> Path``.
    """
    def _write(name: str, payload: Any) -> Path:
        path = tmp_path / name
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path

    return _write