# FILE: src/nlp/train.py
"""FlowLang NLP training pipeline.

Orchestrates the full NLP model lifecycle:

1. Load cleaned training frame (features + ``label`` + ``family``).
2. Fit a :class:`src.nlp.flowlang.FlowLang` serialiser on the numeric
   features.
3. Serialise every row to a token string (``FlowLang.transform``).
4. Fit a :class:`src.nlp.vectorizer.FlowVectorizer` on the token strings.
5. Stratified train/val split.
6. Fit the calibrated :class:`src.nlp.classifier.FlowClassifier`.
7. Evaluate on the validation split (accuracy, macro-F1, per-class).
8. Persist the three fitted components as a single artifact directory
   under ``artifacts/models/nlp/flowlang_linear/<version>/``.

Exposes:
    * :func:`train_flowlang` — programmatic entry point (called by
      ``pipelines/05_train_nlp.py``).
    * :class:`TrainingResult` — structured, JSON-serialisable output.

Synopsis objective served: §4.5 NLP training; dashboard page 07
(Model Lab) reads the metrics from the artifact.
"""

from __future__ import annotations

import datetime as _dt
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from config.paths import PATHS, rel
from src.nlp.classifier import ClassifierConfig, FlowClassifier
from src.nlp.flowlang import FlowLang, FlowLangConfig, fit_flowlang
from src.nlp.vectorizer import FlowVectorizer, VectorizerConfig
from src.utils.io import write_json
from src.utils.logger import get_logger
from src.utils.seed import set_global_seed
from src.utils.timer import Timer
from src.utils.validate import ModelError

_LOG = get_logger("nlp.train")

MODEL_DIR: Path = PATHS.artifacts_models / "nlp" / "flowlang_linear"
DEFAULT_VERSION: str = "0.1.0"


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class TrainingResult:
    """Outcome of a FlowLang training run.

    Attributes:
        version: Semver of the artifact.
        model_dir: Repo-relative artifact directory.
        n_train: Training rows.
        n_val: Validation rows.
        n_classes: Number of canonical labels.
        classes: Ordered labels.
        accuracy: Validation accuracy.
        macro_f1: Validation macro-F1.
        weighted_f1: Validation weighted F1.
        per_class_report: ``sklearn.classification_report(output_dict=True)``.
        flowlang_state: Serialised :class:`FlowLang` state.
        vectorizer_summary: Compact summary of the fitted vectoriser.
        classifier_config: Classifier config used.
        elapsed_seconds: Wall-clock cost.
        trained_at: ISO-8601 timestamp.
        random_state: Seed used.
    """

    version: str
    model_dir: str
    n_train: int
    n_val: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    accuracy: float = 0.0
    macro_f1: float = 0.0
    weighted_f1: float = 0.0
    per_class_report: dict[str, Any] = field(default_factory=dict)
    flowlang_state: dict[str, Any] = field(default_factory=dict)
    vectorizer_summary: dict[str, Any] = field(default_factory=dict)
    classifier_config: dict[str, Any] = field(default_factory=dict)
    elapsed_seconds: float = 0.0
    trained_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    random_state: int = 1337

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view of the result.

        Returns:
            Dict with all fields in primitive types.
        """
        return {
            "version": self.version,
            "model_dir": self.model_dir,
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "n_classes": int(self.n_classes),
            "classes": list(self.classes),
            "accuracy": float(self.accuracy),
            "macro_f1": float(self.macro_f1),
            "weighted_f1": float(self.weighted_f1),
            "per_class_report": self.per_class_report,
            "flowlang_state": self.flowlang_state,
            "vectorizer_summary": self.vectorizer_summary,
            "classifier_config": self.classifier_config,
            "elapsed_seconds": float(self.elapsed_seconds),
            "trained_at": self.trained_at,
            "random_state": int(self.random_state),
        }


# --------------------------------------------------------------------------- #
# Training entry
# --------------------------------------------------------------------------- #
def train_flowlang(df: pd.DataFrame,
                   feature_columns: list[str] | None = None,
                   version: str = DEFAULT_VERSION,
                   test_size: float = 0.2,
                   random_state: int = 1337,
                   max_rows: int | None = 300_000,
                   vectorizer_config: VectorizerConfig | None = None,
                   classifier_config: ClassifierConfig | None = None) -> TrainingResult:
    """Train, validate, and persist a FlowLang classifier.

    Args:
        df: Cleaned training frame with ``label`` and ``family`` columns.
        feature_columns: Numeric columns to serialise. Defaults to every
            numeric column except the targets.
        version: Semver of the artifact directory.
        test_size: Fraction held out for validation.
        random_state: Seed for split and models.
        max_rows: Optional cap on training rows (deterministic subsample).
        vectorizer_config: Optional override; defaults to project config.
        classifier_config: Optional override; defaults to project config.

    Returns:
        A populated :class:`TrainingResult`.

    Raises:
        ModelError: If required columns are missing, the frame is empty,
            or training fails.
    """
    if df.empty:
        raise ModelError("cannot train FlowLang on an empty frame")
    for required in ("label", "family"):
        if required not in df.columns:
            raise ModelError(f"training frame missing column {required!r}")

    set_global_seed(random_state)

    # Subsample if requested (deterministic).
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)].reset_index(drop=True)

    # Feature subset.
    if feature_columns is None:
        feature_columns = [
            c for c in working.columns
            if c not in {"label", "family"} and np.issubdtype(working[c].dtype, np.number)
        ]
    if not feature_columns:
        raise ModelError("no numeric feature columns available for FlowLang")

    with Timer("nlp.train") as t:
        # --- 1. stratified split ---------------------------------------- #
        stratify_key = working["label"].astype(str)
        try:
            train_df, val_df = train_test_split(
                working,
                test_size=float(test_size),
                stratify=stratify_key,
                random_state=random_state,
            )
        except ValueError as exc:
            raise ModelError(f"failed train/val split: {exc}") from exc

        # --- 2. fit FlowLang serialiser --------------------------------- #
        flowlang = fit_flowlang(
            train_df,
            numeric_features=feature_columns,
            protocol_column="protocol",
        )
        train_tokens = flowlang.transform(train_df)
        val_tokens = flowlang.transform(val_df)

        # --- 3. fit vectoriser ----------------------------------------- #
        vectorizer = FlowVectorizer(config=vectorizer_config).fit(train_tokens)
        X_train = vectorizer.transform(train_tokens)
        X_val = vectorizer.transform(val_tokens)

        # --- 4. fit classifier ----------------------------------------- #
        classifier = FlowClassifier(config=classifier_config).fit(
            X_train,
            y=train_df["label"].astype(str).tolist(),
            families=train_df["family"].astype(str).tolist(),
        )

        # --- 5. validate ----------------------------------------------- #
        prediction = classifier.predict(X_val)
        y_val = val_df["label"].astype(str).tolist()
        try:
            accuracy = float(accuracy_score(y_val, prediction.labels))
            macro_f1 = float(f1_score(y_val, prediction.labels, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_val, prediction.labels, average="weighted", zero_division=0))
            per_class = classification_report(
                y_val, prediction.labels, output_dict=True, zero_division=0,
            )
        except ValueError as exc:
            raise ModelError(f"validation failed: {exc}") from exc

        # --- 6. persist ------------------------------------------------ #
        model_dir = MODEL_DIR / version
        model_dir.mkdir(parents=True, exist_ok=True)
        _persist_artifacts(
            model_dir=model_dir,
            flowlang=flowlang,
            vectorizer=vectorizer,
            classifier=classifier,
        )

    result = TrainingResult(
        version=version,
        model_dir=rel(model_dir),
        n_train=int(len(train_df)),
        n_val=int(len(val_df)),
        n_classes=len(classifier.classes),
        classes=list(classifier.classes),
        accuracy=accuracy,
        macro_f1=macro_f1,
        weighted_f1=weighted_f1,
        per_class_report=per_class,
        flowlang_state=flowlang.to_state(),
        vectorizer_summary=vectorizer.state_summary(),
        classifier_config=asdict(classifier.config),
        elapsed_seconds=float(t.elapsed or 0.0),
        random_state=int(random_state),
    )

    # Persist the training report.
    write_json(result.as_dict(), model_dir / "training_result.json", indent=2)

    _LOG.info(
        "flowlang training complete",
        extra={
            "macro_f1": macro_f1,
            "accuracy": accuracy,
            "n_train": result.n_train,
            "n_val": result.n_val,
            "elapsed_seconds": result.elapsed_seconds,
        },
    )
    return result


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def _persist_artifacts(model_dir: Path,
                       flowlang: FlowLang,
                       vectorizer: FlowVectorizer,
                       classifier: FlowClassifier) -> None:
    """Write the three fitted components to ``model_dir``.

    Args:
        model_dir: Destination directory.
        flowlang: Fitted :class:`FlowLang`.
        vectorizer: Fitted :class:`FlowVectorizer`.
        classifier: Fitted :class:`FlowClassifier`.

    Side effects:
        Writes ``flowlang_state.json``, ``vectorizer/word.npz``,
        ``vectorizer/char.npz``, ``vectorizer/config.json`` and
        ``classifier.joblib`` under ``model_dir``.
    """
    write_json(flowlang.to_state(), model_dir / "flowlang_state.json", indent=2)
    vectorizer.save(model_dir / "vectorizer")
    classifier.save(model_dir / "classifier.joblib")


# --------------------------------------------------------------------------- #
# Load
# --------------------------------------------------------------------------- #
@dataclass
class LoadedFlowLangModel:
    """Bundle of a loaded FlowLang NLP model.

    Attributes:
        flowlang: Fitted serialiser.
        vectorizer: Fitted vectoriser.
        classifier: Fitted classifier.
        model_dir: Repo-relative artifact directory.
    """

    flowlang: FlowLang
    vectorizer: FlowVectorizer
    classifier: FlowClassifier
    model_dir: str


def load_model(version: str = DEFAULT_VERSION) -> LoadedFlowLangModel:
    """Load a persisted FlowLang model.

    Args:
        version: Semver of the artifact.

    Returns:
        A :class:`LoadedFlowLangModel`.

    Raises:
        ModelError: If any file is missing or malformed.
    """
    model_dir = MODEL_DIR / version
    if not model_dir.exists():
        raise ModelError(f"NLP model {version} not found at {rel(model_dir)}")

    flowlang_path = model_dir / "flowlang_state.json"
    vectorizer_dir = model_dir / "vectorizer"
    classifier_path = model_dir / "classifier.joblib"

    for path in (flowlang_path, vectorizer_dir, classifier_path):
        if not path.exists():
            raise ModelError(f"NLP artifact missing: {rel(path)}")

    try:
        flowlang_state = json.loads(flowlang_path.read_text(encoding="utf-8"))
        flowlang = FlowLang.from_state(flowlang_state)
        vectorizer = FlowVectorizer.load(vectorizer_dir)
        classifier = FlowClassifier.load(classifier_path)
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed loading FlowLang model: {exc}") from exc

    _LOG.info(
        "flowlang model loaded",
        extra={"version": version, "model_dir": rel(model_dir)},
    )
    return LoadedFlowLangModel(
        flowlang=flowlang,
        vectorizer=vectorizer,
        classifier=classifier,
        model_dir=rel(model_dir),
    )


# --------------------------------------------------------------------------- #
# Convenience: score a single frame end-to-end
# --------------------------------------------------------------------------- #
def score_frame(model: LoadedFlowLangModel,
                df: pd.DataFrame,
                batch_size: int = 50_000) -> pd.DataFrame:
    """Score ``df`` end-to-end and return a tidy result frame.

    Batched to prevent MemoryError on large validation sets.

    Args:
        model: Loaded FlowLang model.
        df: Frame with the same numeric feature columns as training.
        batch_size: Number of rows to score at once.

    Returns:
        DataFrame with columns ``label_pred``, ``family_pred``,
        ``confidence``, and one ``proba_<class>`` column per class.

    Raises:
        ModelError: If scoring fails.
    """
    out_frames: list[pd.DataFrame] = []
    
    try:
        for start_idx in range(0, len(df), batch_size):
            end_idx = min(start_idx + batch_size, len(df))
            batch_df = df.iloc[start_idx:end_idx]
            
            tokens = model.flowlang.transform(batch_df)
            X = model.vectorizer.transform(tokens)
            prediction = model.classifier.predict(X)
            
            batch_out = pd.DataFrame(
                {
                    "label_pred": prediction.labels,
                    "family_pred": prediction.families,
                    "confidence": prediction.confidence,
                },
                index=batch_df.index,
            )
            for i, cls in enumerate(prediction.classes):
                batch_out[f"proba_{cls}"] = prediction.probabilities[:, i]
                
            out_frames.append(batch_out)
            
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed scoring frame: {exc}") from exc
        
    return pd.concat(out_frames)
# --------------------------------------------------------------------------- #
# Hyperparameter tuning
# --------------------------------------------------------------------------- #
@dataclass
class TuningPoint:
    """One hyperparameter configuration evaluated during tuning.

    Attributes:
        config: The config tried.
        macro_f1: Validation macro-F1.
        accuracy: Validation accuracy.
    """

    config: dict[str, Any]
    macro_f1: float
    accuracy: float


def tune_flowlang(df: pd.DataFrame,
                  feature_columns: list[str] | None = None,
                  max_rows: int | None = 100_000,
                  test_size: float = 0.2,
                  random_state: int = 1337) -> list[TuningPoint]:
    """Grid-tune the FlowLang vectoriser and classifier over a small grid.

    Args:
        df: Cleaned training frame.
        feature_columns: Numeric features to serialise.
        max_rows: Optional cap for tuning runs.
        test_size: Fraction held out for validation.
        random_state: Seed.

    Returns:
        List of :class:`TuningPoint` sorted by ``macro_f1`` descending.

    Raises:
        ModelError: If tuning fails.
    """
    grid = [
        VectorizerConfig(min_df=2, max_features=50_000),
        VectorizerConfig(min_df=3, max_features=100_000),
        VectorizerConfig(min_df=5, max_features=200_000),
    ]
    classifier_grid = [
        ClassifierConfig(sgd_alpha=1.0e-5, svc_c=0.5),
        ClassifierConfig(sgd_alpha=1.0e-4, svc_c=0.5),
        ClassifierConfig(sgd_alpha=1.0e-5, svc_c=1.0),
    ]
    points: list[TuningPoint] = []
    for vec_cfg in grid:
        for cls_cfg in classifier_grid:
            try:
                result = train_flowlang(
                    df,
                    feature_columns=feature_columns,
                    version=f"tune_{len(points):03d}",
                    test_size=test_size,
                    random_state=random_state,
                    max_rows=max_rows,
                    vectorizer_config=vec_cfg,
                    classifier_config=cls_cfg,
                )
            except ModelError as exc:
                _LOG.warning("tuning point failed", extra={"error": str(exc)})
                continue
            points.append(
                TuningPoint(
                    config={
                        "min_df": vec_cfg.min_df,
                        "max_features": vec_cfg.max_features,
                        "sgd_alpha": cls_cfg.sgd_alpha,
                        "svc_c": cls_cfg.svc_c,
                    },
                    macro_f1=result.macro_f1,
                    accuracy=result.accuracy,
                )
            )
    points.sort(key=lambda p: -p.macro_f1)
    return points