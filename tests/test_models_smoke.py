# FILE: tests/test_models_smoke.py
"""Smoke tests for the three ML model families.

Each model is exercised end-to-end on a tiny synthetic frame (few
hundred rows) that mimics the canonical CSE-CIC-IDS2018 schema. The
tests do **not** train for real accuracy — they assert the pipeline
runs, produces the expected output shapes, and exposes the public API
the rest of the project depends on.

Covered:

* :class:`src.nlp.train.train_flowlang` + :func:`src.nlp.train.load_model`
  + :func:`src.nlp.train.score_frame`
* :class:`src.nlp.classifier.FlowClassifier` fit / predict_proba / predict
* :class:`src.nlp.explain_ngrams.attribute_row` on the trained model
* :class:`src.ann.mlp.SklearnMLP` fit / predict / save / load
* :class:`src.ann.train.train_ann` for the sklearn backend
* :class:`src.hybrid.rules.RuleSet` evaluation
* :class:`src.hybrid.risk_score.compute_risk_scores` on synthetic hits
* :class:`src.hybrid.fusion.fuse_batch` on synthetic signals

Deep models are excluded — TensorFlow is not a hard requirement for CI
in this phase; the deep pipeline is exercised by ``pipelines/06`` in a
GPU-capable environment.

Synopsis objective served: §8 DoD (happy-path smoke-testable without
manual edits).

Side effects: writes model artifacts into ``tmp_path`` only.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.utils.validate import HybridError, ModelError


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
_FEATURES: tuple[str, ...] = (
    "flow_duration",
    "tot_fwd_pkts",
    "tot_bwd_pkts",
    "totlen_fwd_pkts",
    "totlen_bwd_pkts",
    "bytes_per_second",
    "packets_per_second",
    "fwd_byte_ratio",
    "syn_flag_cnt",
    "rst_flag_cnt",
    "dst_port",
    "protocol",
)


def _frame(rows_per_class: int = 30) -> pd.DataFrame:
    """Return a small synthetic flow DataFrame for the smoke tests.

    Args:
        rows_per_class: Rows per canonical label.

    Returns:
        DataFrame with ``label``, ``family`` and the ``_FEATURES`` columns.
    """
    rng = np.random.default_rng(1337)
    labels = [
        ("benign", "benign"),
        ("dos_hulk", "dos"),
        ("ddos_hoic", "ddos"),
        ("ftp_bruteforce", "brute_force"),
    ]
    rows: list[dict[str, object]] = []
    for label, family in labels:
        for _ in range(rows_per_class):
            row: dict[str, object] = {"label": label, "family": family}
            for column in _FEATURES:
                if column == "dst_port":
                    row[column] = float(rng.choice([21, 22, 80, 443]))
                elif column == "protocol":
                    row[column] = float(rng.choice([6, 17]))
                elif column == "fwd_byte_ratio":
                    row[column] = float(rng.uniform(0.0, 1.0))
                else:
                    row[column] = float(abs(rng.normal(1_000, 200)))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# NLP smoke
# --------------------------------------------------------------------------- #
def test_flowlang_train_and_score(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The full FlowLang training loop must run and score a small frame."""
    from src.nlp import train as nlp_train

    # Redirect model dir to tmp_path.
    model_dir = tmp_path / "nlp" / "flowlang_linear"
    monkeypatch.setattr(nlp_train, "MODEL_DIR", model_dir, raising=True)

    df = _frame(rows_per_class=30)
    result = nlp_train.train_flowlang(
        df,
        feature_columns=list(_FEATURES),
        version="0.0.1",
        test_size=0.25,
        random_state=1337,
        max_rows=None,
    )
    assert result.macro_f1 >= 0.0
    assert result.n_classes >= 2
    assert "flowlang_state" in result.as_dict()

    loaded = nlp_train.load_model("0.0.1")
    scored = nlp_train.score_frame(loaded, df.head(10))
    assert set(["label_pred", "family_pred", "confidence"]).issubset(scored.columns)
    assert len(scored) == 10


def test_flowlang_classifier_predict_proba_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``predict_proba`` must be ``(n_rows, n_classes)``."""
    from src.nlp import train as nlp_train

    monkeypatch.setattr(nlp_train, "MODEL_DIR", tmp_path / "nlp" / "flowlang_linear")
    df = _frame(rows_per_class=20)
    result = nlp_train.train_flowlang(
        df, feature_columns=list(_FEATURES), version="0.0.2", max_rows=None,
    )
    loaded = nlp_train.load_model("0.0.2")
    n_rows = 5
    proba = loaded.classifier.predict_proba(
        loaded.vectorizer.transform(loaded.flowlang.transform(df.head(n_rows))),
    )
    assert proba.shape == (n_rows, len(loaded.classifier.classes))
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


def test_ngram_attribution_returns_tokens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``attribute_row`` must return a non-empty token list."""
    from src.nlp import train as nlp_train
    from src.nlp.explain_ngrams import attribute_row

    monkeypatch.setattr(nlp_train, "MODEL_DIR", tmp_path / "nlp" / "flowlang_linear")
    df = _frame(rows_per_class=20)
    nlp_train.train_flowlang(
        df, feature_columns=list(_FEATURES), version="0.0.3", max_rows=None,
    )
    loaded = nlp_train.load_model("0.0.3")
    tokens = loaded.flowlang.transform(df.head(1))
    X = loaded.vectorizer.transform(tokens)
    attribution = attribute_row(loaded.vectorizer, loaded.classifier, X, top_k=10)
    assert attribution.predicted_class in loaded.classifier.classes
    assert len(attribution.tokens) > 0


# --------------------------------------------------------------------------- #
# ANN smoke
# --------------------------------------------------------------------------- #
def test_sklearn_mlp_fit_predict_save_load(tmp_path: Path) -> None:
    """The sklearn MLP must fit, predict, save and reload."""
    from src.ann.mlp import SklearnMLP, SklearnMLPConfig

    X = np.random.default_rng(1337).normal(size=(80, len(_FEATURES))).astype("float32")
    y = np.array(["benign"] * 40 + ["dos_hulk"] * 40)
    model = SklearnMLP(config=SklearnMLPConfig(max_iter=50, early_stopping=False))
    model.fit(X, y)
    proba = model.predict_proba(X[:5])
    assert proba.shape == (5, 2)
    assert all(label in {"benign", "dos_hulk"} for label in model.predict(X[:5]))

    path = tmp_path / "sklearn_mlp.joblib"
    model.save(path)
    restored = SklearnMLP.load(path)
    assert np.allclose(restored.predict_proba(X[:5]), proba)


def test_ann_train_pipeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``train_ann`` must run on the sklearn backend."""
    from src.ann import train as ann_train

    monkeypatch.setattr(ann_train, "MODEL_ROOT", tmp_path / "ann")
    df = _frame(rows_per_class=20)
    result = ann_train.train_ann(
        df,
        backend="sklearn",
        feature_columns=list(_FEATURES),
        label_column="label",
        version="0.0.1",
        cv_folds=2,
        random_state=1337,
        max_rows=None,
    )
    assert result.mean_macro_f1 >= 0.0
    assert len(result.folds) == 2


# --------------------------------------------------------------------------- #
# Hybrid smoke
# --------------------------------------------------------------------------- #
def test_ruleset_evaluates_against_synthetic_frame() -> None:
    """The default rule set must evaluate without raising."""
    from src.hybrid.rules import build_default_ruleset

    ruleset = build_default_ruleset()
    df = _frame(rows_per_class=10)
    hits = ruleset.evaluate(df)
    assert len(hits) == len(ruleset.rules)
    for hit in hits:
        assert hit.mask.shape[0] == len(df)


def test_risk_score_and_fusion_end_to_end() -> None:
    """``compute_risk_scores`` and ``fuse_batch`` must fuse cleanly."""
    from src.hybrid.fusion import fuse_batch
    from src.hybrid.risk_score import compute_risk_scores

    df = _frame(rows_per_class=5)
    rng = np.random.default_rng(1337)
    n_rows = len(df)
    rule_hits = [
        {
            "rule_id": "R_HIGH_SYN",
            "family": "dos",
            "severity": 0.5,
            "mask": np.zeros(n_rows, dtype=bool),
        }
    ]
    rule_hits[0]["mask"][0] = True
    anomaly = rng.uniform(0.0, 1.0, size=n_rows).astype("float32")
    proba = rng.uniform(0.0, 1.0, size=(n_rows, 3))
    proba = proba / proba.sum(axis=1, keepdims=True)
    families = ["benign"] * n_rows
    families[0] = "dos"
    labels = list(df["label"].astype(str))

    risk = compute_risk_scores(
        rule_hits=rule_hits,
        anomaly_scores=anomaly,
        probabilities=proba,
        families=families,
    )
    assert risk.scores.shape == (n_rows,)
    assert risk.scores.min() >= 0 and risk.scores.max() <= 100

    fused = fuse_batch(
        df=df,
        rule_hits=rule_hits,
        anomaly_scores=anomaly,
        probabilities=proba,
        predicted_labels=labels,
        predicted_families=families,
    )
    assert len(fused.verdicts) == n_rows
    for v in fused.verdicts:
        assert v.verdict in {"BENIGN", "SUSPICIOUS", "MALICIOUS"}
        assert v.packet_label.endswith("-pkt")


def test_fuse_batch_requires_matching_lengths() -> None:
    """Mismatched label/family lengths must raise :class:`HybridError`."""
    from src.hybrid.fusion import fuse_batch

    df = _frame(rows_per_class=3)
    with pytest.raises(HybridError):
        fuse_batch(
            df=df,
            rule_hits=[],
            anomaly_scores=np.zeros(len(df)),
            probabilities=np.ones((len(df), 2)) / 2,
            predicted_labels=["benign"] * len(df),
            predicted_families=[],
        )


# --------------------------------------------------------------------------- #
# Cross-family
# --------------------------------------------------------------------------- #
def test_training_requires_label_and_family() -> None:
    """``train_flowlang`` and ``train_ann`` must reject frames without targets."""
    from src.ann.train import train_ann
    from src.nlp.train import train_flowlang

    df = pd.DataFrame({"x": np.zeros(10)})
    with pytest.raises(ModelError):
        train_flowlang(df, feature_columns=["x"], version="0.0.9", max_rows=None)
    with pytest.raises(ModelError):
        train_ann(df, backend="sklearn", feature_columns=["x"], version="0.0.9")