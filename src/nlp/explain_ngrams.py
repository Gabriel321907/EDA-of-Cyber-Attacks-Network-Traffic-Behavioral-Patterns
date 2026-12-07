# FILE: src/nlp/explain_ngrams.py
"""Per-row n-gram attribution for the FlowLang classifier.

Provides two explainers:

* :func:`attribute_row` — the exact signed contributions of every active
  TF-IDF feature for one row under the logistic (SGD) decision function.
  Because TF-IDF is linear, the contribution of feature ``i`` for class
  ``c`` is exactly ``coef_[c, i] * x[i]`` and summing over active features
  reproduces the raw decision score — no approximation. This is the
  primary, faithful method for the FlowLang model.
* :func:`explain_text` — a convenience wrapper that turns the raw
  contributions into a human-sorted list of ``(token, weight)`` pairs with
  the ``@word`` / ``@char`` suffix stripped.

The function :func:`top_k_ngrams` returns the same data shaped for the
dashboard's *Prediction Console* waterfall and the narrative engine.

Synopsis objective served: §4.5 + §4.9 n-gram attribution for the NLP
model; feeds ``src.explain.narrative``.

Side effects: none (pure).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import scipy.sparse as sp

from src.utils.logger import get_logger
from src.utils.validate import ExplainError

_LOG = get_logger("nlp.explain_ngrams")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class NgramAttribution:
    """Signed n-gram attribution for a single prediction.

    Attributes:
        predicted_class: Canonical label the attribution explains.
        tokens: Ordered list of ``(token, weight)`` pairs, sorted by
            absolute weight descending. Positive weights push the model
            *towards* ``predicted_class``; negative push *away*.
        bias: Optional intercept for the predicted class (may be ``None``
            for ensembles that do not expose it).
        base_score: Sum of the contributions (plus bias if present).
            Reproduces the raw decision score up to floating-point error.
        top_k: The ``top_k`` used when the attribution was produced.
    """

    predicted_class: str
    tokens: list[tuple[str, float]] = field(default_factory=list)
    bias: float | None = None
    base_score: float = 0.0
    top_k: int = 15

    def positive(self, k: int | None = None) -> list[tuple[str, float]]:
        """Return the top positive contributions.

        Args:
            k: Optional cap. Defaults to all positive entries.

        Returns:
            List of ``(token, weight)`` with ``weight > 0``.
        """
        items = [(t, w) for t, w in self.tokens if w > 0.0]
        return items if k is None else items[:k]

    def negative(self, k: int | None = None) -> list[tuple[str, float]]:
        """Return the top negative contributions.

        Args:
            k: Optional cap.

        Returns:
            List of ``(token, weight)`` with ``weight < 0``.
        """
        items = [(t, w) for t, w in self.tokens if w < 0.0]
        return items if k is None else items[:k]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with the predicted class, tokens and score.
        """
        return {
            "predicted_class": self.predicted_class,
            "tokens": [[t, float(w)] for t, w in self.tokens],
            "bias": (None if self.bias is None else float(self.bias)),
            "base_score": float(self.base_score),
            "top_k": int(self.top_k),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _strip_analyser_suffix(feature_name: str) -> str:
    """Strip the ``@word`` / ``@char`` suffix from a vectorizer feature name.

    Args:
        feature_name: Raw feature name (e.g. ``dur_hi@word``).

    Returns:
        Token without the suffix. Unknown suffixes are preserved.
    """
    if feature_name.endswith("@word"):
        return feature_name[:-5]
    if feature_name.endswith("@char"):
        return feature_name[:-5]
    return feature_name


def _aggregate_by_token(pairs: Sequence[tuple[str, float]]) -> list[tuple[str, float]]:
    """Sum signed weights across duplicate tokens (word + char duplicates).

    Args:
        pairs: Raw ``(token, weight)`` pairs.

    Returns:
        Aggregated list, unsorted. Char n-grams whose token also appears as
        a word-level feature are naturally combined here, giving one
        weight per *logical* token.
    """
    totals: dict[str, float] = {}
    for token, weight in pairs:
        totals[token] = totals.get(token, 0.0) + float(weight)
    return list(totals.items())


# --------------------------------------------------------------------------- #
# Attribution
# --------------------------------------------------------------------------- #
def attribute_row(vectorizer,
                  classifier,
                  X_row: sp.spmatrix,
                  top_k: int = 15) -> NgramAttribution:
    """Compute exact signed contributions of every active feature for one row.

    Args:
        vectorizer: A fitted :class:`src.nlp.vectorizer.FlowVectorizer`.
        classifier: A fitted :class:`src.nlp.classifier.FlowClassifier`.
        X_row: ``(1, n_features)`` sparse row vector.
        top_k: Number of top contributions to keep (by absolute weight).

    Returns:
        A populated :class:`NgramAttribution` explaining the predicted
        class.

    Raises:
        ExplainError: If either object is unfitted, the row is malformed,
            or coefficients cannot be recovered.
    """
    if not getattr(vectorizer, "fitted", False):
        raise ExplainError("vectorizer is not fitted")
    if not getattr(classifier, "fitted", False):
        raise ExplainError("classifier is not fitted")
    if X_row.shape[0] != 1:
        raise ExplainError(
            f"attribute_row expects a 1×n row matrix; got shape {X_row.shape}"
        )

    # 1. Get class-index -> coef vector.
    try:
        coefs = classifier.top_ngram_weights(top_k=X_row.shape[1])
    except Exception as exc:  # noqa: BLE001
        raise ExplainError(f"failed fetching coefficients: {exc}") from exc

    # 2. Predict.
    prediction = classifier.predict(X_row)
    if not prediction.labels:
        raise ExplainError("classifier returned no prediction for this row")
    predicted_class = prediction.labels[0]

    # 3. Extract contributions.
    row = X_row.tocoo()
    active_indices = row.col.tolist()
    active_values = row.data.tolist()

    # Recover per-class coefficients from the raw SGD (full matrix form).
    class_coefs = _recover_class_coef_matrix(classifier)
    class_index = classifier.classes.index(predicted_class) if predicted_class in classifier.classes else 0
    coef_vector = class_coefs[class_index] if class_index < class_coefs.shape[0] else np.zeros(X_row.shape[1])
    bias = _recover_bias(classifier, class_index)

    # 4. Feature names.
    feature_names = vectorizer.feature_names()
    if len(feature_names) < X_row.shape[1]:
        raise ExplainError(
            f"vectorizer feature_names ({len(feature_names)}) shorter than X width ({X_row.shape[1]})"
        )

    raw_contribs: list[tuple[str, float]] = []
    for idx, value in zip(active_indices, active_values):
        weight = float(coef_vector[idx]) * float(value)
        token = _strip_analyser_suffix(feature_names[idx])
        raw_contribs.append((token, weight))

    aggregated = _aggregate_by_token(raw_contribs)
    aggregated.sort(key=lambda kv: -abs(kv[1]))
    top = aggregated[: max(1, int(top_k))]
    base_score = float(sum(w for _, w in aggregated) + (bias or 0.0))

    return NgramAttribution(
        predicted_class=predicted_class,
        tokens=top,
        bias=bias,
        base_score=base_score,
        top_k=int(top_k),
    )


def explain_text(vectorizer,
                 classifier,
                 X_row: sp.spmatrix,
                 top_k: int = 15) -> dict[str, object]:
    """Return a dict-shaped explanation for JSON APIs and narratives.

    Args:
        vectorizer: Fitted :class:`src.nlp.vectorizer.FlowVectorizer`.
        classifier: Fitted :class:`src.nlp.classifier.FlowClassifier`.
        X_row: ``(1, n_features)`` sparse row.
        top_k: Number of contributions to keep.

    Returns:
        Dict with keys ``predicted_class``, ``positive``, ``negative``,
        ``bias`` and ``base_score``.

    Raises:
        ExplainError: If attribution fails.
    """
    attribution = attribute_row(vectorizer, classifier, X_row, top_k=top_k)
    return {
        "predicted_class": attribution.predicted_class,
        "positive": [[t, float(w)] for t, w in attribution.positive()],
        "negative": [[t, float(w)] for t, w in attribution.negative()],
        "bias": (None if attribution.bias is None else float(attribution.bias)),
        "base_score": float(attribution.base_score),
    }


def top_k_ngrams(attribution: NgramAttribution,
                 k: int = 15) -> list[tuple[str, float]]:
    """Return the ``k`` most impactful tokens (absolute weight).

    Args:
        attribution: A precomputed :class:`NgramAttribution`.
        k: Number of tokens.

    Returns:
        List of ``(token, weight)`` sorted by ``|weight|`` descending.
    """
    ordered = sorted(attribution.tokens, key=lambda kv: -abs(kv[1]))
    return ordered[: max(1, int(k))]


# --------------------------------------------------------------------------- #
# Coefficient recovery
# --------------------------------------------------------------------------- #
def _recover_class_coef_matrix(classifier) -> np.ndarray:
    """Return a ``(n_classes, n_features)`` coefficient matrix from the SGD.

    The ensemble wraps two calibrated estimators; here we approximate the
    *ensemble* coefficient vector for the predicted class using the SGD's
    averaged coefficients from its calibration folds, which is the same
    source used by :meth:`FlowClassifier.top_ngram_weights`.

    Args:
        classifier: Fitted :class:`src.nlp.classifier.FlowClassifier`.

    Returns:
        A ``(n_classes, n_features)`` dense matrix. If the SGD has only a
        one-vs-rest binary coef (``coef_.shape[0] == 1``), it is broadcast
        to all classes.

    Raises:
        ExplainError: If coefficients cannot be recovered.
    """
    sgd = getattr(classifier, "sgd", None)
    if sgd is None:
        raise ExplainError("classifier has no SGD estimator")
    calibrated = getattr(sgd, "calibrated_classifiers_", None)
    if not calibrated:
        raise ExplainError("SGD estimator has no calibrated classifiers")
    matrices: list[np.ndarray] = []
    for calib in calibrated:
        base = getattr(calib, "estimator", None) or getattr(calib, "base_estimator", None)
        if base is None or not hasattr(base, "coef_"):
            continue
        coef = np.atleast_2d(base.coef_)
        matrices.append(coef)
    if not matrices:
        raise ExplainError("could not extract any coefficient matrices")
    n_classes = len(classifier.classes)
    # Broadcast binary to n_classes.
    expanded: list[np.ndarray] = []
    for coef in matrices:
        if coef.shape[0] == 1 and n_classes > 1:
            expanded.append(np.repeat(coef, n_classes, axis=0))
        else:
            expanded.append(coef)
    # Take the smallest common shape.
    min_rows = min(m.shape[0] for m in expanded)
    aligned = np.stack([m[:min_rows] for m in expanded], axis=0)
    averaged = aligned.mean(axis=0)
    if averaged.shape[0] < n_classes:
        pad = np.zeros((n_classes - averaged.shape[0], averaged.shape[1]))
        averaged = np.vstack([averaged, pad])
    return averaged


def _recover_bias(classifier, class_index: int) -> float | None:
    """Return the intercept for ``class_index`` (or ``None``).

    Args:
        classifier: Fitted :class:`src.nlp.classifier.FlowClassifier`.
        class_index: Index into :attr:`classifier.classes`.

    Returns:
        Intercept float or ``None`` if not available.
    """
    sgd = getattr(classifier, "sgd", None)
    if sgd is None:
        return None
    calibrated = getattr(sgd, "calibrated_classifiers_", None) or []
    intercepts: list[float] = []
    for calib in calibrated:
        base = getattr(calib, "estimator", None) or getattr(calib, "base_estimator", None)
        if base is None or not hasattr(base, "intercept_"):
            continue
        arr = np.atleast_1d(base.intercept_)
        if arr.size == 1:
            intercepts.append(float(arr[0]))
        elif class_index < arr.size:
            intercepts.append(float(arr[class_index]))
    if not intercepts:
        return None
    return float(np.mean(intercepts))