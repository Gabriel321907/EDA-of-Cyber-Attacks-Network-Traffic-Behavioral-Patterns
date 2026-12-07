# FILE: src/explain/lime_explainer.py
"""LIME-based feature attribution for the ANN and any tabular model.

Wraps :class:`lime.lime_tabular.LimeTabularExplainer` behind a stable
interface that returns per-row signed contributions in the same shape as
:mod:`src.explain.shap_explainer`, so the narrative engine and the
dashboard can consume either backend identically.

The explainer is fitted on a small background sample of the training data
(deterministic subsample). It supports:

* :meth:`LimeExplainer.explain` for a batch of rows.
* :meth:`LimeExplainer.explain_one` for a single row.
* Pickle persistence via :meth:`save` / :meth:`load`.

LIME is inherently stochastic; we seed the background sampler and force
``random_state`` at every explainer call so repeated invocations on the
same row are identical.

Synopsis objective served: §4.9 Explain — LIME for the ANN; dashboard page
08 (Prediction Console waterfall).

Side effects: none.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from config.paths import rel
from src.utils.logger import get_logger
from src.utils.validate import ExplainError

_LOG = get_logger("explain.lime")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class LimeContribution:
    """Signed LIME contribution for one feature.

    Attributes:
        feature: Canonical feature name.
        value: Raw feature value for the row.
        weight: Signed LIME weight (positive pushes toward the predicted
            class, negative away).
    """

    feature: str
    value: float
    weight: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the contribution.
        """
        return asdict(self)


@dataclass
class LimeExplanation:
    """LIME explanation for one row.

    Attributes:
        predicted_class: Predicted class index.
        predicted_class_name: Human label (if class names were provided).
        predicted_probability: Model posterior for the predicted class.
        intercept: The LIME intercept (base value for the local surrogate).
        contributions: Sorted list of :class:`LimeContribution` by
            absolute weight descending.
        n_features: Number of features in the model input.
    """

    predicted_class: int = 0
    predicted_class_name: str = ""
    predicted_probability: float = 0.0
    intercept: float = 0.0
    contributions: list[LimeContribution] = field(default_factory=list)
    n_features: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with contributions serialised.
        """
        return {
            "predicted_class": int(self.predicted_class),
            "predicted_class_name": self.predicted_class_name,
            "predicted_probability": float(self.predicted_probability),
            "intercept": float(self.intercept),
            "n_features": int(self.n_features),
            "contributions": [c.as_dict() for c in self.contributions],
        }

    def top_k(self, k: int = 10) -> list[LimeContribution]:
        """Return the top-``k`` contributions by absolute weight.

        Args:
            k: Number of contributions to keep.

        Returns:
            List of :class:`LimeContribution`.
        """
        return self.contributions[: max(1, int(k))]


# --------------------------------------------------------------------------- #
# Explainer
# --------------------------------------------------------------------------- #
class LimeExplainer:
    """LIME explainer for tabular models.

    Attributes:
        model: The fitted estimator. Must expose ``predict_proba``.
        feature_names: Ordered feature names.
        class_names: Optional ordered class labels.
        background: The background sample used to fit LIME.
        explainer: The underlying LIME explainer object.
        num_samples: Number of perturbed samples LIME uses per row.
        random_state: Seed passed to LIME on every explanation.
    """

    def __init__(self,
                 model: Any,
                 feature_names: Sequence[str],
                 background: np.ndarray,
                 class_names: Sequence[str] | None = None,
                 num_samples: int = 500,
                 random_state: int = 1337) -> None:
        if model is None:
            raise ExplainError("LimeExplainer requires a fitted model")
        if not hasattr(model, "predict_proba"):
            raise ExplainError("LIME requires a model with predict_proba")
        if not feature_names:
            raise ExplainError("LimeExplainer requires feature names")
        if background is None or np.asarray(background).ndim != 2:
            raise ExplainError("LimeExplainer requires a 2-D background sample")
        self.model = model
        self.feature_names: list[str] = list(feature_names)
        self.class_names: list[str] = list(class_names) if class_names else []
        self.background: np.ndarray = np.asarray(background, dtype="float64")
        self.num_samples: int = int(num_samples)
        self.random_state: int = int(random_state)
        self.explainer: Any = None
        self._build_explainer()

    def _build_explainer(self) -> None:
        """Construct the LIME tabular explainer.

        Raises:
            ExplainError: If ``lime`` is unavailable or construction fails.
        """
        try:
            from lime.lime_tabular import LimeTabularExplainer  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ExplainError(
                "lime is required for LIME explanations; install lime>=0.2"
            ) from exc
        try:
            self.explainer = LimeTabularExplainer(
                training_data=self.background,
                feature_names=self.feature_names,
                class_names=self.class_names or None,
                mode="classification",
                discretize_continuous=True,
                random_state=self.random_state,
            )
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed building LIME explainer: {exc}") from exc
        _LOG.info(
            "lime explainer built",
            extra={
                "n_features": len(self.feature_names),
                "background_rows": int(self.background.shape[0]),
            },
        )

    # ------------------------------------------------------------------ #
    # Explanations
    # ------------------------------------------------------------------ #
    def explain(self,
                X: np.ndarray,
                labels: int | Sequence[int] | None = None,
                top_k: int | None = 15) -> list[LimeExplanation]:
        """Explain every row of ``X``.

        Args:
            X: ``(n_rows, n_features)`` feature matrix.
            labels: Optional single class index applied to every row, or
                a per-row sequence. ``None`` (default) uses the predicted
                class of each row.
            top_k: If not ``None``, keep only the top-``k`` absolute
                contributions per row.

        Returns:
            List of :class:`LimeExplanation`, one per row.

        Raises:
            ExplainError: If the shape is wrong or a LIME call fails.
        """
        arr = np.asarray(X, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != len(self.feature_names):
            raise ExplainError(
                f"expected {len(self.feature_names)} features; got {arr.shape[1]}"
            )
        per_row_labels: list[int | None]
        if labels is None:
            per_row_labels = [None] * arr.shape[0]
        elif isinstance(labels, (int, np.integer)):
            per_row_labels = [int(labels)] * arr.shape[0]
        else:
            seq = list(labels)
            if len(seq) != arr.shape[0]:
                raise ExplainError(
                    f"labels length {len(seq)} != X rows {arr.shape[0]}"
                )
            per_row_labels = [int(v) for v in seq]

        results: list[LimeExplanation] = []
        for i in range(arr.shape[0]):
            try:
                exp = self.explainer.explain_instance(
                    data_row=arr[i],
                    predict_fn=self.model.predict_proba,
                    num_features=len(self.feature_names),
                    num_samples=self.num_samples,
                    labels=(per_row_labels[i],) if per_row_labels[i] is not None else None,
                )
            except Exception as exc:  # noqa: BLE001
                raise ExplainError(f"LIME failed on row {i}: {exc}") from exc
            results.append(self._to_explanation(exp, arr[i], top_k=top_k))
        return results

    def explain_one(self,
                    x: np.ndarray,
                    label: int | None = None,
                    top_k: int | None = 15) -> LimeExplanation:
        """Explain a single row.

        Args:
            x: ``(n_features,)`` feature vector.
            label: Optional class index to explain.
            top_k: Optional cap on the number of contributions.

        Returns:
            A :class:`LimeExplanation`.

        Raises:
            ExplainError: If the input has the wrong shape.
        """
        arr = np.asarray(x, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        results = self.explain(arr, labels=label, top_k=top_k)
        if not results:
            raise ExplainError("no explanation produced")
        return results[0]

    def _to_explanation(self,
                        lime_exp: Any,
                        row: np.ndarray,
                        top_k: int | None) -> LimeExplanation:
        """Convert a LIME ``Explanation`` to our dataclass.

        Args:
            lime_exp: Result of ``LimeTabularExplainer.explain_instance``.
            row: The original feature row.
            top_k: Optional cap.

        Returns:
            A :class:`LimeExplanation`.
        """
        predict_proba = np.asarray(self.model.predict_proba(row.reshape(1, -1)))
        predicted_class = int(np.argmax(predict_proba, axis=1)[0])
        predicted_prob = float(predict_proba[0, predicted_class])
        # LIME gives (feature_description, weight) pairs; we map the
        # description back to the original feature name via the ``split``
        # convention (``feature<=value``, ``feature>value``, or the
        # feature name itself for categorical features).
        as_list = lime_exp.as_list(label=predicted_class)
        contributions: list[LimeContribution] = []
        for description, weight in as_list:
            feature_name = _feature_from_description(description, self.feature_names)
            index = self.feature_names.index(feature_name) if feature_name in self.feature_names else -1
            value = float(row[index]) if 0 <= index < len(row) else 0.0
            contributions.append(
                LimeContribution(feature=feature_name, value=value, weight=float(weight))
            )
        contributions.sort(key=lambda c: -abs(c.weight))
        if top_k is not None:
            contributions = contributions[: max(1, int(top_k))]
        class_name = (
            self.class_names[predicted_class]
            if 0 <= predicted_class < len(self.class_names)
            else ""
        )
        try:
            intercept = float(lime_exp.intercept[predicted_class])
        except (AttributeError, IndexError, TypeError):
            intercept = 0.0
        return LimeExplanation(
            predicted_class=predicted_class,
            predicted_class_name=class_name,
            predicted_probability=predicted_prob,
            intercept=intercept,
            contributions=contributions,
            n_features=len(self.feature_names),
        )

    # ------------------------------------------------------------------ #
    # Summary + persistence
    # ------------------------------------------------------------------ #
    def summary_matrix(self, X: np.ndarray,
                       labels: int | None = None) -> pd.DataFrame:
        """Return per-row LIME weights as a DataFrame.

        Args:
            X: Feature matrix.
            labels: Optional single class index for every row.

        Returns:
            DataFrame with one column per feature.
        """
        explanations = self.explain(X, labels=labels, top_k=None)
        rows = []
        for exp in explanations:
            by_feature = {c.feature: c.weight for c in exp.contributions}
            rows.append(
                {name: by_feature.get(name, 0.0) for name in self.feature_names}
            )
        return pd.DataFrame(rows)

    def save(self, path: Path) -> Path:
        """Persist the explainer via pickle.

        Args:
            path: Destination file path.

        Returns:
            The destination path.

        Raises:
            ExplainError: If the write fails.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed saving LIME explainer: {exc}") from exc
        _LOG.info("lime explainer saved", extra={"path": rel(path)})
        return path

    @classmethod
    def load(cls, path: Path) -> "LimeExplainer":
        """Load a persisted LIME explainer.

        Args:
            path: Source file path.

        Returns:
            The restored :class:`LimeExplainer`.

        Raises:
            ExplainError: If the file is missing or malformed.
        """
        if not path.exists():
            raise ExplainError(f"LIME explainer not found: {rel(path)}")
        try:
            with path.open("rb") as fh:
                obj = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed loading LIME explainer: {exc}") from exc
        if not isinstance(obj, LimeExplainer):
            raise ExplainError(
                f"unexpected object in {rel(path)}: {type(obj).__name__}"
            )
        return obj

    def state_summary(self) -> dict[str, Any]:
        """Return a compact summary of the explainer.

        Returns:
            Dict with dimensions and hyperparameters.
        """
        return {
            "n_features": len(self.feature_names),
            "n_classes": len(self.class_names),
            "background_rows": int(self.background.shape[0]),
            "num_samples": int(self.num_samples),
            "random_state": int(self.random_state),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _feature_from_description(description: str,
                              feature_names: Sequence[str]) -> str:
    """Recover the original feature name from a LIME description string.

    LIME emits strings like ``"flow_duration <= 0.53"``,
    ``"dst_port > 1024.00"``, or just ``"protocol_tcp"`` for one-hot
    features. We strip the comparison suffix and match against the
    feature name list.

    Args:
        description: The description string LIME produced.
        feature_names: Ordered feature names.

    Returns:
        The recovered feature name. If no match is found, the
        description is returned unchanged (safe fallback).
    """
    description = str(description).strip()
    for operator in ("<=", ">=", "<", ">", "="):
        if operator in description:
            candidate = description.split(operator, 1)[0].strip()
            if candidate in feature_names:
                return candidate
            # Try longest-prefix match against the feature list.
            best = ""
            for name in feature_names:
                if candidate.startswith(name) and len(name) > len(best):
                    best = name
            return best or candidate
    # Categorical / one-hot: ``feature_name_value``.
    best = ""
    for name in feature_names:
        if description.startswith(f"{name}_") and len(name) > len(best):
            best = name
    return best or description


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def build_lime_for_model(model: Any,
                         feature_names: Sequence[str],
                         background: np.ndarray,
                         class_names: Sequence[str] | None = None,
                         random_state: int = 1337) -> LimeExplainer:
    """Build a :class:`LimeExplainer`.

    Args:
        model: Fitted estimator with ``predict_proba``.
        feature_names: Ordered feature names.
        background: Background sample (usually a training subset).
        class_names: Optional ordered class labels.
        random_state: Seed passed to LIME.

    Returns:
        A configured :class:`LimeExplainer`.
    """
    return LimeExplainer(
        model=model,
        feature_names=feature_names,
        background=background,
        class_names=class_names,
        random_state=random_state,
    )


def explain_batch(model: Any,
                  X: np.ndarray,
                  feature_names: Sequence[str],
                  background: np.ndarray,
                  class_names: Sequence[str] | None = None,
                  top_k: int = 15) -> list[dict[str, Any]]:
    """Explain a batch of rows and return JSON-ready dicts.

    Args:
        model: Fitted estimator.
        X: Feature matrix.
        feature_names: Feature names.
        background: Background sample.
        class_names: Optional class names.
        top_k: Contributions per row.

    Returns:
        List of JSON-ready explanation dicts.
    """
    explainer = build_lime_for_model(
        model=model,
        feature_names=feature_names,
        background=background,
        class_names=class_names,
    )
    return [exp.as_dict() for exp in explainer.explain(X, top_k=top_k)]