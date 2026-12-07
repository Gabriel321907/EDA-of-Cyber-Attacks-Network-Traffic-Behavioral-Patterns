# FILE: src/explain/shap_explainer.py
"""SHAP-based feature attribution for tabular models.

Exposes a single :class:`ShapExplainer` class that:

* auto-selects the appropriate SHAP backend for a fitted estimator
  (``TreeExplainer`` for tree ensembles, ``LinearExplainer`` for linear
  models, ``KernelExplainer`` capped at 200 samples for anything else);
* returns per-row signed contributions in a tidy, JSON-serialisable form;
* exposes a ``summary_plot`` helper to feed the dashboard;

The class is picklable (delegates to the underlying ``shap`` objects) and
caches the constructed explainer so repeated calls on the same model are
cheap.

Synopsis objective served: §4.9 Explain — SHAP TreeExplainer / Linear /
Kernel; user requirement: "feature attribution of all ML models".

Side effects: none.
"""

from __future__ import annotations

import pickle
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from config.paths import rel
from src.utils.io import load_config
from src.utils.logger import get_logger
from src.utils.validate import ExplainError

_LOG = get_logger("explain.shap")


# --------------------------------------------------------------------------- #
# Dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class FeatureContribution:
    """Signed SHAP contribution for one feature in one row.

    Attributes:
        feature: Canonical feature name.
        value: Raw feature value for this row.
        shap_value: Signed SHAP value (positive pushes prediction toward
            the chosen class, negative away from it).
    """

    feature: str
    value: float
    shap_value: float

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the contribution.
        """
        return asdict(self)


@dataclass
class ShapExplanation:
    """SHAP explanation for a single row.

    Attributes:
        predicted_class: Class index the explanation is for.
        predicted_class_name: Human label for that class (if known).
        base_value: The SHAP base value (expected model output).
        contributions: List of :class:`FeatureContribution` sorted by
            absolute value descending.
        method: The SHAP backend used.
        n_features: Number of features in the model input.
    """

    predicted_class: int = 0
    predicted_class_name: str = ""
    base_value: float = 0.0
    contributions: list[FeatureContribution] = field(default_factory=list)
    method: str = ""
    n_features: int = 0

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict with the contributions serialised.
        """
        return {
            "predicted_class": int(self.predicted_class),
            "predicted_class_name": self.predicted_class_name,
            "base_value": float(self.base_value),
            "method": self.method,
            "n_features": int(self.n_features),
            "contributions": [c.as_dict() for c in self.contributions],
        }

    def top_k(self, k: int = 10) -> list[FeatureContribution]:
        """Return the top-``k`` contributions by absolute SHAP value.

        Args:
            k: Number of contributions to keep.

        Returns:
            List of :class:`FeatureContribution`.
        """
        return self.contributions[: max(1, int(k))]


# --------------------------------------------------------------------------- #
# Explainer
# --------------------------------------------------------------------------- #
class ShapExplainer:
    """Backend-selecting SHAP explainer.

    Attributes:
        model: The fitted estimator.
        feature_names: Ordered feature names.
        class_names: Optional ordered class labels.
        method: The selected SHAP backend (``"tree"``, ``"linear"``,
            ``"kernel"``, ``"deep"``, ``"unknown"``).
        explainer: The underlying SHAP explainer object.
        background: Reference data used by KernelExplainer (a small
            sample of the training set).
    """

    def __init__(self,
                 model: Any,
                 feature_names: Sequence[str],
                 class_names: Sequence[str] | None = None,
                 background: np.ndarray | None = None,
                 kernel_max_samples: int = 200) -> None:
        if model is None:
            raise ExplainError("ShapExplainer requires a fitted model")
        if not feature_names:
            raise ExplainError("ShapExplainer requires feature names")
        self.model = model
        self.feature_names: list[str] = list(feature_names)
        self.class_names: list[str] = list(class_names) if class_names else []
        self.kernel_max_samples: int = int(kernel_max_samples)
        self.background: np.ndarray | None = background
        self.method: str = "unknown"
        self.explainer: Any = None
        self._build_explainer()

    # ------------------------------------------------------------------ #
    # Explainer construction
    # ------------------------------------------------------------------ #
    def _build_explainer(self) -> None:
        """Choose and construct the appropriate SHAP explainer.

        Raises:
            ExplainError: If SHAP is not installed or none of the
                supported backends applies.
        """
        try:
            import shap  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ExplainError(
                "shap is required for SHAP explanations; install shap>=0.44"
            ) from exc
        model = self.model
        try:
            if _is_tree_model(model):
                self.explainer = shap.TreeExplainer(model)
                self.method = "tree"
            elif _is_linear_model(model):
                background = self._resolve_background()
                self.explainer = shap.LinearExplainer(model, background)
                self.method = "linear"
            else:
                background = self._resolve_background()
                if background is None or background.shape[0] < 2:
                    raise ExplainError(
                        "KernelExplainer requires background data of at least 2 rows"
                    )
                self.explainer = shap.KernelExplainer(model.predict_proba, background)
                self.method = "kernel"
        except ExplainError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed building SHAP explainer: {exc}") from exc
        _LOG.info(
            "shap explainer built",
            extra={"method": self.method, "n_features": len(self.feature_names)},
        )

    def _resolve_background(self) -> np.ndarray | None:
        """Return the background sample for Kernel / Linear explainers.

        Returns:
            ``(n_bg, n_features)`` float array or ``None``.
        """
        if self.background is None:
            return None
        arr = np.asarray(self.background, dtype="float64")
        if arr.ndim != 2 or arr.shape[0] < 2:
            return None
        if arr.shape[0] > self.kernel_max_samples:
            rng = np.random.default_rng(1337)
            idx = rng.choice(arr.shape[0], size=self.kernel_max_samples, replace=False)
            arr = arr[np.sort(idx)]
        return arr

    # ------------------------------------------------------------------ #
    # Explanations
    # ------------------------------------------------------------------ #
    def explain(self,
                X: np.ndarray,
                class_index: int | None = None,
                top_k: int | None = 15) -> list[ShapExplanation]:
        """Explain every row of ``X``.

        Args:
            X: ``(n_rows, n_features)`` feature matrix.
            class_index: The class to explain. When ``None`` (default),
                the predicted class of each row is used.
            top_k: If not ``None``, only the top-``k`` absolute SHAP
                values are returned per row.

        Returns:
            List of :class:`ShapExplanation`, one per row.

        Raises:
            ExplainError: If the shape is wrong or SHAP inference fails.
        """
        arr = np.asarray(X, dtype="float64")
        if arr.ndim != 2:
            raise ExplainError(f"X must be 2-D; got shape {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ExplainError(
                f"expected {len(self.feature_names)} features; got {arr.shape[1]}"
            )
        try:
            raw = self.explainer.shap_values(arr)
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"SHAP inference failed: {exc}") from exc

        shap_per_class, base_per_class = _normalise_shap_output(
            raw, self.explainer.expected_value, n_rows=arr.shape[0],
        )
        predictions = self._resolve_predictions(arr)
        results: list[ShapExplanation] = []
        for i in range(arr.shape[0]):
            cls = class_index if class_index is not None else int(predictions[i])
            # Guard the class index against multi-output models.
            if cls >= shap_per_class.shape[0]:
                cls = 0
            row_shap = shap_per_class[cls, i, :]
            base = float(base_per_class[cls]) if cls < len(base_per_class) else 0.0
            contributions = [
                FeatureContribution(
                    feature=name,
                    value=float(arr[i, j]),
                    shap_value=float(row_shap[j]),
                )
                for j, name in enumerate(self.feature_names)
            ]
            contributions.sort(key=lambda c: -abs(c.shap_value))
            if top_k is not None:
                contributions = contributions[: max(1, int(top_k))]
            class_name = (
                self.class_names[cls] if 0 <= cls < len(self.class_names) else ""
            )
            results.append(
                ShapExplanation(
                    predicted_class=int(cls),
                    predicted_class_name=class_name,
                    base_value=base,
                    contributions=contributions,
                    method=self.method,
                    n_features=len(self.feature_names),
                )
            )
        return results

    def explain_one(self,
                    x: np.ndarray,
                    class_index: int | None = None,
                    top_k: int | None = 15) -> ShapExplanation:
        """Explain a single row.

        Args:
            x: ``(n_features,)`` array.
            class_index: Optional class to explain.
            top_k: Optional cap on the number of contributions.

        Returns:
            A :class:`ShapExplanation`.

        Raises:
            ExplainError: If the row has the wrong shape.
        """
        arr = np.asarray(x, dtype="float64")
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        results = self.explain(arr, class_index=class_index, top_k=top_k)
        if not results:
            raise ExplainError("no explanation produced")
        return results[0]

    def _resolve_predictions(self, X: np.ndarray) -> np.ndarray:
        """Return the predicted class index for each row.

        Args:
            X: Feature matrix.

        Returns:
            Integer label vector.
        """
        if hasattr(self.model, "predict_proba"):
            proba = np.asarray(self.model.predict_proba(X))
            return np.argmax(proba, axis=1)
        if hasattr(self.model, "predict"):
            preds = np.asarray(self.model.predict(X))
            if preds.dtype.kind in "iu":
                return preds.astype(int)
            # Map label strings to indices using the classifier's classes
            # if it has them.
            classes = getattr(self.model, "classes_", None)
            if classes is not None:
                mapping = {str(c): i for i, c in enumerate(classes)}
                return np.array([mapping.get(str(v), 0) for v in preds], dtype=int)
            return np.zeros(X.shape[0], dtype=int)
        return np.zeros(X.shape[0], dtype=int)

    # ------------------------------------------------------------------ #
    # Summary + persistence
    # ------------------------------------------------------------------ #
    def summary_matrix(self, X: np.ndarray,
                       class_index: int | None = None) -> pd.DataFrame:
        """Return a per-row SHAP matrix as a DataFrame.

        Args:
            X: Feature matrix.
            class_index: Optional class index to explain for every row.

        Returns:
            DataFrame with one column per feature, indexed by row number.
        """
        explanations = self.explain(X, class_index=class_index, top_k=None)
        rows: list[dict[str, float]] = []
        for exp in explanations:
            by_feature = {c.feature: c.shap_value for c in exp.contributions}
            rows.append(
                {name: by_feature.get(name, 0.0) for name in self.feature_names}
            )
        return pd.DataFrame(rows)

    def save(self, path: Path) -> Path:
        """Persist the SHAP explainer to ``path`` via pickle.

        SHAP explainer objects are not trivially JSON-serialisable; we
        pickle the whole :class:`ShapExplainer` so it can be warmed on
        start by the API without re-running the backend selection logic.

        Args:
            path: Destination file path.

        Returns:
            The destination path.

        Raises:
            ExplainError: If the write fails.

        Side effects:
            Writes ``path``.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("wb") as fh:
                pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed saving SHAP explainer: {exc}") from exc
        _LOG.info("shap explainer saved", extra={"path": rel(path)})
        return path

    @classmethod
    def load(cls, path: Path) -> "ShapExplainer":
        """Load a persisted SHAP explainer.

        Args:
            path: Source file path.

        Returns:
            The restored :class:`ShapExplainer`.

        Raises:
            ExplainError: If the file is missing or cannot be deserialised.
        """
        if not path.exists():
            raise ExplainError(f"SHAP explainer not found: {rel(path)}")
        try:
            with path.open("rb") as fh:
                obj = pickle.load(fh)
        except Exception as exc:  # noqa: BLE001
            raise ExplainError(f"failed loading SHAP explainer: {exc}") from exc
        if not isinstance(obj, ShapExplainer):
            raise ExplainError(f"unexpected object in {rel(path)}: {type(obj).__name__}")
        return obj

    def state_summary(self) -> dict[str, Any]:
        """Return a compact summary of the explainer's state.

        Returns:
            Dict with method, feature/class counts, and background size.
        """
        return {
            "method": self.method,
            "n_features": len(self.feature_names),
            "n_classes": len(self.class_names),
            "background_rows": (
                0 if self.background is None else int(self.background.shape[0])
            ),
            "kernel_max_samples": int(self.kernel_max_samples),
        }


# --------------------------------------------------------------------------- #
# Backend detection
# --------------------------------------------------------------------------- #
_TREE_HINTS: tuple[str, ...] = (
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
    "HistGradientBoostingClassifier",
    "XGBClassifier",
    "LGBMClassifier",
    "CatBoostClassifier",
    "DecisionTreeClassifier",
)

_LINEAR_HINTS: tuple[str, ...] = (
    "LogisticRegression",
    "LinearSVC",
    "RidgeClassifier",
    "SGDClassifier",
    "Perceptron",
    "PassiveAggressiveClassifier",
)


def _is_tree_model(model: Any) -> bool:
    """Return ``True`` if ``model`` is a tree ensemble.

    Args:
        model: Any fitted estimator.

    Returns:
        Boolean flag.
    """
    name = type(model).__name__
    if any(name.endswith(hint) or hint in name for hint in _TREE_HINTS):
        return True
    # Some models wrap a tree; inspect ``estimators_`` if present.
    return hasattr(model, "estimators_") and not hasattr(model, "coef_")


def _is_linear_model(model: Any) -> bool:
    """Return ``True`` if ``model`` is a linear classifier.

    Args:
        model: Any fitted estimator.

    Returns:
        Boolean flag.
    """
    name = type(model).__name__
    if any(name.endswith(hint) or hint in name for hint in _LINEAR_HINTS):
        return True
    return hasattr(model, "coef_") and not _is_tree_model(model)


# --------------------------------------------------------------------------- #
# SHAP output normalisation
# --------------------------------------------------------------------------- #
def _normalise_shap_output(raw: Any,
                           expected_value: Any,
                           n_rows: int) -> tuple[np.ndarray, list[float]]:
    """Normalise SHAP's various output shapes.

    SHAP returns different shapes for different backends:
        - single-output tree: ``(n_rows, n_features)``
        - multi-output tree:  ``list`` of ``(n_rows, n_features)``
        - linear:             ``(n_rows, n_features)``
        - kernel:             ``(n_rows, n_features)`` or list thereof

    Args:
        raw: The ``shap_values`` return.
        expected_value: The ``explainer.expected_value`` attribute.
        n_rows: Number of rows requested.

    Returns:
        Tuple ``(shap_per_class, base_per_class)`` where
        ``shap_per_class`` is ``(n_classes, n_rows, n_features)`` and
        ``base_per_class`` is a list of floats.

    Raises:
        ExplainError: If ``raw`` cannot be interpreted.
    """
    if isinstance(raw, list):
        stack = np.stack([np.asarray(item, dtype="float64") for item in raw], axis=0)
    else:
        arr = np.asarray(raw, dtype="float64")
        if arr.ndim == 2:
            stack = arr[np.newaxis, :, :]
        elif arr.ndim == 3:
            # Shape is (n_rows, n_features, n_classes) — the modern SHAP
            # convention; move the class axis to the front.
            stack = np.transpose(arr, (2, 0, 1))
        else:
            raise ExplainError(f"unsupported SHAP output shape: {arr.shape}")
    if stack.shape[1] != n_rows:
        raise ExplainError(
            f"SHAP returned {stack.shape[1]} rows; expected {n_rows}"
        )
    bases: list[float]
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        bases = [float(x) for x in np.asarray(expected_value).reshape(-1).tolist()]
    else:
        bases = [float(expected_value)]
    return stack, bases


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def build_explainer_for_model(model: Any,
                              feature_names: Sequence[str],
                              class_names: Sequence[str] | None = None,
                              background: np.ndarray | None = None) -> ShapExplainer:
    """Build a :class:`ShapExplainer` for ``model``.

    Reads ``evaluation.shap_kernel_max_samples`` from the config to
    determine the KernelExplainer cap.

    Args:
        model: A fitted estimator.
        feature_names: Ordered feature names.
        class_names: Optional ordered class names.
        background: Optional background sample for Kernel / Linear.

    Returns:
        A configured :class:`ShapExplainer`.
    """
    try:
        cfg = load_config()
        cap = int(
            ((cfg.get("evaluation", {}) or {}).get("shap_kernel_max_samples", 200))
        )
    except Exception:  # noqa: BLE001
        cap = 200
    return ShapExplainer(
        model=model,
        feature_names=feature_names,
        class_names=class_names,
        background=background,
        kernel_max_samples=cap,
    )


def explain_batch(model: Any,
                  X: np.ndarray,
                  feature_names: Sequence[str],
                  class_names: Sequence[str] | None = None,
                  background: np.ndarray | None = None,
                  top_k: int = 15) -> list[dict[str, Any]]:
    """Explain a batch of rows and return JSON-ready dicts.

    Args:
        model: Fitted estimator.
        X: ``(n_rows, n_features)`` matrix.
        feature_names: Feature names.
        class_names: Optional class names.
        background: Optional background sample.
        top_k: Number of contributions per row.

    Returns:
        List of JSON-ready explanation dicts, one per row.
    """
    explainer = build_explainer_for_model(
        model=model,
        feature_names=feature_names,
        class_names=class_names,
        background=background,
    )
    explanations = explainer.explain(X, top_k=top_k)
    return [exp.as_dict() for exp in explanations]