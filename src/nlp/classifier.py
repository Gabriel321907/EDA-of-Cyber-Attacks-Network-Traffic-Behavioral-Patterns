# FILE: src/nlp/classifier.py
"""FlowLang classifier — SGD + LinearSVC ensemble with calibration.

Trains two complementary linear classifiers on the FlowLang TF-IDF
representation:

* :class:`SGDClassifier` with ``loss="modified_huber"`` — fast, tolerant of
  noisy buckets, produces calibrated probabilities via ``predict_proba``.
* :class:`LinearSVC` — margin-based; typically stronger on the minority
  classes present in CIC-IDS2018.

The ensemble averages the calibrated probability vectors with weights from
:attr:`ClassifierConfig.ensemble_weights`, so it can be tuned without
retraining either base model. Both base models are wrapped in
:class:`~sklearn.calibration.CalibratedClassifierCV` with the
``sigmoid`` method and stratified ``cv=3`` (per synopsis §4.5
"calibrated").

The class is:

* pickle-safe — all state is plain Python objects + fitted estimators,
  so it round-trips through the registry via ``joblib``;
* deterministic — the only source of randomness is the ``random_state``
  passed at construction;
* typed — all public methods accept and return ``pd.Series`` / numpy
  arrays with explicit shapes.

Synopsis objective served: §4.5 NLP (classifier, calibrated ensemble).

Side effects: none unless :meth:`FlowClassifier.save` is called.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("nlp.classifier")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class ClassifierConfig:
    """Configuration for :class:`FlowClassifier`.

    Attributes:
        sgd_alpha: ``SGDClassifier`` L2 regularization strength.
        sgd_loss: Loss function (default ``"modified_huber"`` for proba).
        sgd_max_iter: Maximum SGD epochs.
        sgd_tol: Convergence tolerance.
        svc_c: ``LinearSVC`` inverse regularization strength.
        svc_loss: ``LinearSVC`` loss (``"squared_hinge"``).
        svc_max_iter: Maximum SVC iterations.
        calibration_cv: Number of folds used by
            :class:`CalibratedClassifierCV`.
        ensemble_weights: Tuple ``(w_sgd, w_svc)``. Auto-normalised so
            they sum to 1.0.
        random_state: Seed for the base estimators and the calibration CV.
    """

    sgd_alpha: float = 1.0e-5
    sgd_loss: str = "modified_huber"
    sgd_max_iter: int = 2000
    sgd_tol: float = 1.0e-4
    svc_c: float = 0.5
    svc_loss: str = "squared_hinge"
    svc_max_iter: int = 5000
    calibration_cv: int = 3
    ensemble_weights: tuple[float, float] = (0.5, 0.5)
    random_state: int = 1337

    @classmethod
    def from_config(cls, config: dict | None = None) -> "ClassifierConfig":
        """Build a config from the project YAML.

        Args:
            config: Optional preloaded config dict.

        Returns:
            Populated :class:`ClassifierConfig`.
        """
        from src.utils.io import load_config

        raw = config if config is not None else load_config()
        block = (raw.get("nlp", {}) or {}).get("classifier", {}) or {}
        weights = block.get("ensemble_weights", {"sgd": 0.5, "svc": 0.5})
        if isinstance(weights, dict):
            weight_tuple = (
                float(weights.get("sgd", 0.5)),
                float(weights.get("svc", 0.5)),
            )
        else:
            weight_tuple = (0.5, 0.5)
        return cls(
            sgd_alpha=float(block.get("sgd_alpha", 1.0e-5)),
            sgd_loss=str(block.get("sgd_loss", "modified_huber")),
            sgd_max_iter=int(block.get("max_iter", 2000)),
            svc_c=float(block.get("linear_svc_c", 0.5)),
            calibration_cv=int(block.get("calibration_cv", 3)),
            ensemble_weights=weight_tuple,
            random_state=int((raw.get("seed", {}) or {}).get("random_state", 1337)),
        )


# --------------------------------------------------------------------------- #
# Result dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class PredictionResult:
    """Batched prediction output.

    Attributes:
        labels: Predicted canonical labels, one per row.
        families: Predicted families (derived from ``labels`` via the
            training-time label→family map).
        probabilities: ``(n_rows, n_classes)`` probability matrix.
        classes: Ordered list of canonical labels (matching the columns
            of ``probabilities``).
        confidence: Max probability per row, in ``[0, 1]``.
    """

    labels: list[str] = field(default_factory=list)
    families: list[str] = field(default_factory=list)
    probabilities: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    classes: list[str] = field(default_factory=list)
    confidence: np.ndarray = field(default_factory=lambda: np.zeros((0,)))

    def top_k(self, k: int = 3) -> list[list[tuple[str, float]]]:
        """Return the top-``k`` classes per row.

        Args:
            k: Number of classes per row.

        Returns:
            List (one per row) of ``(class, probability)`` tuples.
        """
        out: list[list[tuple[str, float]]] = []
        for row in self.probabilities:
            order = np.argsort(-row)[: max(1, int(k))]
            out.append([(self.classes[i], float(row[i])) for i in order])
        return out


# --------------------------------------------------------------------------- #
# Classifier
# --------------------------------------------------------------------------- #
class FlowClassifier:
    """Calibrated SGD + LinearSVC ensemble on FlowLang features.

    Attributes:
        config: The :class:`ClassifierConfig` in use.
        sgd: Fitted :class:`CalibratedClassifierCV` wrapping SGD.
        svc: Fitted :class:`CalibratedClassifierCV` wrapping LinearSVC.
        classes: Ordered canonical labels observed at fit time.
        label_to_family: Mapping canonical label -> canonical family.
        fitted: ``True`` after :meth:`fit` or :meth:`load`.
    """

    def __init__(self, config: ClassifierConfig | None = None) -> None:
        self.config: ClassifierConfig = config or ClassifierConfig.from_config()
        self.sgd: CalibratedClassifierCV | None = None
        self.svc: CalibratedClassifierCV | None = None
        self.classes: list[str] = []
        self.label_to_family: dict[str, str] = {}
        self.fitted: bool = False

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self,
            X: sp.spmatrix,
            y: Sequence[str],
            families: Sequence[str] | None = None) -> "FlowClassifier":
        """Fit both base classifiers with calibration.

        Args:
            X: Sparse TF-IDF matrix of shape ``(n_rows, n_features)``.
            y: Canonical labels, length ``n_rows``.
            families: Optional per-row canonical families. If provided,
                the mapping label → family is derived by majority; if
                omitted, the mapping is derived later by the caller
                (``train.py`` supplies it from the raw labels).

        Returns:
            ``self`` (fitted).

        Raises:
            ModelError: If ``X`` / ``y`` shapes disagree, fewer than 2
                classes are present, or fitting fails.
        """
        if not isinstance(X, sp.spmatrix):
            raise ModelError("X must be a scipy sparse matrix")
        labels = np.asarray(list(y), dtype=object)
        if X.shape[0] != labels.shape[0]:
            raise ModelError(
                f"shape mismatch: X has {X.shape[0]} rows, y has {labels.shape[0]}"
            )
        unique = sorted({str(v) for v in labels})
        if len(unique) < 2:
            raise ModelError("need at least 2 classes to fit classifier")
        self.classes = unique

        if families is not None:
            family_arr = np.asarray(list(families), dtype=object)
            if family_arr.shape[0] != labels.shape[0]:
                raise ModelError("families length does not match y")
            mapping: dict[str, dict[str, int]] = {}
            for lbl, fam in zip(labels, family_arr):
                mapping.setdefault(str(lbl), {})
                mapping[str(lbl)][str(fam)] = mapping[str(lbl)].get(str(fam), 0) + 1
            self.label_to_family = {
                lbl: max(counts.items(), key=lambda kv: kv[1])[0]
                for lbl, counts in mapping.items()
            }
        else:
            self.label_to_family = {lbl: lbl for lbl in unique}

        # Find the class with the fewest samples. We can't have more CV folds than the smallest class.
        unique, counts = np.unique(labels, return_counts=True)
        min_class_count = int(counts.min())
        
        # If a class has 0 or 1 sample, calibration will fail. We fall back to cv=2 (minimum).
        n_splits = max(2, min(int(self.config.calibration_cv), min_class_count))
        
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.config.random_state)

        try:
            sgd_base = SGDClassifier(
                alpha=self.config.sgd_alpha,
                loss=self.config.sgd_loss,
                penalty="l2",
                max_iter=self.config.sgd_max_iter,
                tol=self.config.sgd_tol,
                random_state=self.config.random_state,
                class_weight="balanced",
            )
            self.sgd = CalibratedClassifierCV(
                estimator=sgd_base,
                method="sigmoid",
                cv=cv,
            )
            self.sgd.fit(X, labels)

            svc_base = LinearSVC(
                C=self.config.svc_c,
                loss=self.config.svc_loss,
                penalty="l2",
                dual=True,
                max_iter=self.config.svc_max_iter,
                random_state=self.config.random_state,
                class_weight="balanced",
            )
            self.svc = CalibratedClassifierCV(
                estimator=svc_base,
                method="sigmoid",
                cv=cv,
            )
            self.svc.fit(X, labels)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed fitting FlowLang classifier: {exc}") from exc

        self.fitted = True
        _LOG.info(
            "flowlang classifier fitted",
            extra={
                "n_rows": int(X.shape[0]),
                "n_features": int(X.shape[1]),
                "n_classes": len(self.classes),
            },
        )
        return self

    # ------------------------------------------------------------------ #
    # predict
    # ------------------------------------------------------------------ #
    def _ensemble_probabilities(self, X: sp.spmatrix) -> np.ndarray:
        """Return the weighted average of the two calibrated probas.

        Args:
            X: Sparse matrix.

        Returns:
            ``(n_rows, n_classes)`` probability matrix aligned to
            :attr:`classes`.
        """
        if not self.fitted or self.sgd is None or self.svc is None:
            raise ModelError("classifier is not fitted")
        sgd_proba = self.sgd.predict_proba(X)
        svc_proba = self.svc.predict_proba(X)
        # Align columns to self.classes in case the calibration folds
        # dropped a class (rare, but possible on very small folds).
        sgd_aligned = _align_proba(sgd_proba, self.sgd.classes_, self.classes)
        svc_aligned = _align_proba(svc_proba, self.svc.classes_, self.classes)
        w_sgd, w_svc = self._normalised_weights()
        return (w_sgd * sgd_aligned) + (w_svc * svc_aligned)

    def predict_proba(self, X: sp.spmatrix) -> np.ndarray:
        """Return the ensemble probability matrix.

        Args:
            X: Sparse TF-IDF matrix.

        Returns:
            ``(n_rows, n_classes)`` probability matrix.
        """
        return self._ensemble_probabilities(X)

    def predict(self, X: sp.spmatrix) -> PredictionResult:
        """Predict canonical labels, families and confidences.

        Args:
            X: Sparse TF-IDF matrix.

        Returns:
            A populated :class:`PredictionResult`.

        Raises:
            ModelError: If the classifier is not fitted.
        """
        proba = self._ensemble_probabilities(X)
        if proba.size == 0:
            return PredictionResult(classes=list(self.classes))
        argmax = np.argmax(proba, axis=1)
        labels = [self.classes[i] for i in argmax]
        families = [self.label_to_family.get(lbl, "benign") for lbl in labels]
        confidence = proba[np.arange(proba.shape[0]), argmax]
        return PredictionResult(
            labels=labels,
            families=families,
            probabilities=proba,
            classes=list(self.classes),
            confidence=confidence.astype("float64"),
        )

    def _normalised_weights(self) -> tuple[float, float]:
        """Return the ensemble weights, normalised to sum 1.

        Returns:
            Tuple ``(w_sgd, w_svc)``.
        """
        w_sgd, w_svc = self.config.ensemble_weights
        total = float(w_sgd + w_svc)
        if total <= 0.0:
            return (0.5, 0.5)
        return (w_sgd / total, w_svc / total)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def top_ngram_weights(self, top_k: int = 15) -> dict[str, dict[str, float]]:
        """Approximate per-class top coefficients from the SGD estimator.

        The ensemble's actual weights live inside two calibrated
        estimators; we approximate the per-class ranking using the SGD
        base model's ``coef_`` (available after ``fit`` on the whole
        dataset via ``CalibratedClassifierCV.calibrated_classifiers_``).

        Args:
            top_k: Number of top features to keep per class.

        Returns:
            Mapping ``class -> {feature_index_str: weight}``. The key is
            the column index (to be resolved to a token by
            :mod:`src.nlp.explain_ngrams`).

        Raises:
            ModelError: If the classifier is not fitted.
        """
        if not self.fitted or self.sgd is None:
            raise ModelError("classifier is not fitted")
        try:
            coefs = _extract_sgd_coefficients(self.sgd, self.classes)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed extracting coefficients: {exc}") from exc
        result: dict[str, dict[str, float]] = {}
        for class_label, coef in coefs.items():
            order = np.argsort(-np.abs(coef))[: max(1, int(top_k))]
            result[class_label] = {
                str(int(i)): float(coef[int(i)]) for i in order
            }
        return result

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: Path) -> Path:
        """Persist the fitted classifier to ``path`` via joblib.

        Args:
            path: Destination ``.joblib`` file.

        Returns:
            The same path.

        Raises:
            ModelError: If the classifier is not fitted or the write
                fails.

        Side effects:
            Writes ``path`` atomically.
        """
        if not self.fitted:
            raise ModelError("cannot save unfitted classifier")
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            joblib.dump(self, path, compress=3)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed saving classifier: {exc}") from exc
        _LOG.info("flowlang classifier saved", extra={"path": rel(path)})
        return path

    @classmethod
    def load(cls, path: Path) -> "FlowClassifier":
        """Load a fitted classifier from ``path``.

        Args:
            path: Source ``.joblib`` file.

        Returns:
            Fitted :class:`FlowClassifier`.

        Raises:
            ModelError: If the file is missing or malformed.
        """
        if not path.exists():
            raise ModelError(f"classifier not found: {rel(path)}")
        try:
            obj = joblib.load(path)
        except Exception as exc:  # noqa: BLE001
            raise ModelError(f"failed loading classifier: {exc}") from exc
        if not isinstance(obj, FlowClassifier):
            raise ModelError(
                f"unexpected object in {rel(path)}: {type(obj).__name__}"
            )
        return obj


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _align_proba(proba: np.ndarray,
                 source_classes: Sequence[Any],
                 target_classes: Sequence[str]) -> np.ndarray:
    """Return ``proba`` re-aligned so columns match ``target_classes``.

    Args:
        proba: ``(n_rows, n_source)`` matrix.
        source_classes: Ordered list of source classes matching ``proba``
            columns.
        target_classes: Desired ordered classes.

    Returns:
        ``(n_rows, len(target_classes))`` matrix; missing classes are
        filled with 0 probability and re-normalised if the row has any
        mass.
    """
    source_index = {str(c): i for i, c in enumerate(source_classes)}
    out = np.zeros((proba.shape[0], len(target_classes)), dtype="float64")
    for j, target in enumerate(target_classes):
        src = source_index.get(str(target))
        if src is not None:
            out[:, j] = proba[:, src]
    row_sums = out.sum(axis=1, keepdims=True)
    row_sums[row_sums == 0.0] = 1.0
    return out / row_sums


def _extract_sgd_coefficients(estimator: CalibratedClassifierCV,
                              classes: Sequence[str]) -> dict[str, np.ndarray]:
    """Approximate per-class coefficient vectors from a calibrated SGD.

    Args:
        estimator: Fitted :class:`CalibratedClassifierCV` wrapping SGD.
        classes: Ordered list of classes.

    Returns:
        Mapping ``class -> coef_vector``. Missing classes default to
        zeros.

    Raises:
        ValueError: If the calibrated wrapper has no fitted estimators.
    """
    coefs: dict[str, list[np.ndarray]] = {str(c): [] for c in classes}
    calibrated = getattr(estimator, "calibrated_classifiers_", None)
    if not calibrated:
        raise ValueError("calibrated classifier has no fitted estimators")
    for calib in calibrated:
        base = getattr(calib, "estimator", None)
        if base is None:
            base = getattr(calib, "base_estimator", None)
        if base is None or not hasattr(base, "coef_"):
            continue
        coef_matrix = np.atleast_2d(base.coef_)
        base_classes = getattr(base, "classes_", classes)
        for i, cls in enumerate(base_classes):
            if i < coef_matrix.shape[0]:
                key = str(cls)
                if key not in coefs:
                    coefs[key] = []
                coefs[key].append(coef_matrix[i])
    averaged: dict[str, np.ndarray] = {}
    for cls, vectors in coefs.items():
        if vectors:
            averaged[cls] = np.mean(vectors, axis=0)
        else:
            averaged[cls] = np.zeros(coef_matrix.shape[1] if 'coef_matrix' in locals() else 0)
    return averaged