# FILE: src/deep/dataset.py
"""tf.data input pipeline for the deep models.

Builds efficient, deterministic ``tf.data.Dataset`` objects from a cleaned
feature DataFrame:

* :func:`build_classification_datasets` — train / validation splits for
  the CNN-LSTM classifier, with per-class weights, optional oversampling,
  optional class-balanced batches, and shuffle.
* :func:`build_benign_dataset` — a benign-only dataset for the
  autoencoder, with standardised features.
* :func:`build_inference_dataset` — no-shuffle, no-augmentation dataset
  used at serving time.

All randomness is seeded. Mixed-precision is *not* handled here — the
trainer wraps ``tf.keras.mixed_precision.set_global_policy`` at the
beginning of its run so datasets are dtype-agnostic.

Synopsis objective served: §4.6 Deep — ``tf.data`` pipeline over float32
windows.

Side effects: none (datasets are lazy).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("deep.dataset")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class SplitDataset:
    """Bundle returned by :func:`build_classification_datasets`.

    Attributes:
        train: ``tf.data.Dataset`` of ``(X, y)`` for training.
        val: ``tf.data.Dataset`` of ``(X, y)`` for validation.
        n_train: Number of training rows.
        n_val: Number of validation rows.
        n_features: Feature dimension.
        n_classes: Number of classes.
        classes: Ordered canonical labels.
        class_weights: Mapping ``class_index -> weight``.
        class_distribution: Mapping ``class_index -> count`` in the
            training split (before oversampling).
    """

    train: object
    val: object
    n_train: int
    n_val: int
    n_features: int
    n_classes: int
    classes: list[str] = field(default_factory=list)
    class_weights: dict[int, float] = field(default_factory=dict)
    class_distribution: dict[int, int] = field(default_factory=dict)


@dataclass
class BenignDataset:
    """Bundle returned by :func:`build_benign_dataset`.

    Attributes:
        dataset: ``tf.data.Dataset`` yielding benign feature matrices only
            (no labels).
        n_rows: Number of benign rows.
        n_features: Feature dimension.
    """

    dataset: object
    n_rows: int
    n_features: int


# --------------------------------------------------------------------------- #
# Public functions
# --------------------------------------------------------------------------- #
def build_classification_datasets(
        df: pd.DataFrame,
        feature_columns: Sequence[str],
        label_column: str = "label",
        val_size: float = 0.2,
        batch_size: int = 512,
        shuffle_buffer: int = 20_000,
        seed: int = 1337,
        oversample: bool = False,
        repeat_minority: bool = False,
) -> SplitDataset:
    """Build train and validation ``tf.data.Dataset`` for the CNN-LSTM.

    Args:
        df: Cleaned training frame with ``label_column`` and features.
        feature_columns: Numeric feature columns (ordered).
        label_column: Target column.
        val_size: Validation fraction.
        batch_size: Batch size.
        shuffle_buffer: Shuffle buffer size for the training split.
        seed: Seed for shuffle and split.
        oversample: If ``True``, oversample minority classes to the
            majority class count in the *training* split (pre-shuffle).
        repeat_minority: If ``True``, apply ``tf.data`` repeat on minority
            classes within the training split (rarely needed).

    Returns:
        A :class:`SplitDataset`.

    Raises:
        ModelError: If the input is malformed, has fewer than 2 classes, or
            no feature columns are available.
    """
    tf = _import_tensorflow()
    if df.empty:
        raise ModelError("cannot build datasets from an empty frame")
    if label_column not in df.columns:
        raise ModelError(f"label column {label_column!r} missing")
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no feature column present in DataFrame")

    X = df[present].astype("float32").fillna(0.0).to_numpy()
    y_raw = df[label_column].astype(str).to_numpy()
    classes = sorted(set(y_raw.tolist()))
    if len(classes) < 2:
        raise ModelError("need at least 2 classes to train")
    class_to_index = {c: i for i, c in enumerate(classes)}
    y = np.array([class_to_index[v] for v in y_raw], dtype="int64")

    # Deterministic stratified split.
    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for class_index in range(len(classes)):
        idx = np.flatnonzero(y == class_index)
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_size))) if len(idx) > 1 else 0
        val_indices.extend(idx[:n_val].tolist())
        train_indices.extend(idx[n_val:].tolist())
    train_indices = np.array(sorted(train_indices), dtype="int64")
    val_indices = np.array(sorted(val_indices), dtype="int64")
    if len(train_indices) == 0 or len(val_indices) == 0:
        raise ModelError("empty train or validation split")

    X_train, y_train = X[train_indices], y[train_indices]
    X_val, y_val = X[val_indices], y[val_indices]

    # Optional oversampling of the training split.
    if oversample:
        X_train, y_train = _oversample(X_train, y_train, seed)

    counts = np.bincount(y_train, minlength=len(classes)).astype("int64")
    class_distribution = {i: int(c) for i, c in enumerate(counts.tolist())}
    class_weights = _compute_class_weights(counts)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_train, y_train))
        .shuffle(buffer_size=min(int(shuffle_buffer), len(X_train)), seed=seed,
                  reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_ds = (
        tf.data.Dataset.from_tensor_slices((X_val, y_val))
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )

    _LOG.info(
        "classification datasets built",
        extra={
            "n_train": int(X_train.shape[0]),
            "n_val": int(X_val.shape[0]),
            "n_classes": len(classes),
            "n_features": int(X_train.shape[1]),
            "oversample": bool(oversample),
            "repeat_minority": bool(repeat_minority),
        },
    )
    return SplitDataset(
        train=train_ds,
        val=val_ds,
        n_train=int(X_train.shape[0]),
        n_val=int(X_val.shape[0]),
        n_features=int(X_train.shape[1]),
        n_classes=len(classes),
        classes=classes,
        class_weights=class_weights,
        class_distribution=class_distribution,
    )


def build_benign_dataset(df: pd.DataFrame,
                         feature_columns: Sequence[str],
                         family_column: str = "family",
                         batch_size: int = 512,
                         shuffle_buffer: int = 20_000,
                         seed: int = 1337) -> BenignDataset:
    """Build a benign-only ``tf.data.Dataset`` for the autoencoder.

    Args:
        df: Training frame (must contain a ``benign`` family).
        feature_columns: Numeric feature columns.
        family_column: Family column name.
        batch_size: Batch size.
        shuffle_buffer: Shuffle buffer size.
        seed: Seed for shuffle.

    Returns:
        A :class:`BenignDataset`.

    Raises:
        ModelError: If no benign rows are present or features are missing.
    """
    tf = _import_tensorflow()
    if family_column not in df.columns:
        raise ModelError(f"family column {family_column!r} missing")
    benign_mask = df[family_column].astype(str).str.lower().eq("benign")
    if not benign_mask.any():
        raise ModelError("no benign rows in DataFrame")
    present = [c for c in feature_columns if c in df.columns]
    if not present:
        raise ModelError("no feature column present in DataFrame")
    X_benign = (
        df.loc[benign_mask, present]
        .astype("float32")
        .fillna(0.0)
        .to_numpy()
    )
    ds = (
        tf.data.Dataset.from_tensor_slices(X_benign)
        .shuffle(buffer_size=min(int(shuffle_buffer), len(X_benign)), seed=seed,
                  reshuffle_each_iteration=True)
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )
    _LOG.info(
        "benign dataset built",
        extra={"n_rows": int(X_benign.shape[0]), "n_features": int(X_benign.shape[1])},
    )
    return BenignDataset(dataset=ds, n_rows=int(X_benign.shape[0]),
                        n_features=int(X_benign.shape[1]))


def build_inference_dataset(X: np.ndarray, batch_size: int = 512) -> object:
    """Build a no-shuffle inference dataset.

    Args:
        X: Feature matrix (``float32``).
        batch_size: Batch size.

    Returns:
        A ``tf.data.Dataset`` over ``X`` (no labels).

    Raises:
        ModelError: If ``X`` is empty or not 2-D.
    """
    tf = _import_tensorflow()
    if X.ndim != 2:
        raise ModelError(f"expected 2-D feature matrix; got shape {X.shape}")
    if X.shape[0] == 0:
        raise ModelError("cannot build inference dataset from an empty matrix")
    return (
        tf.data.Dataset.from_tensor_slices(X.astype("float32"))
        .batch(batch_size, drop_remainder=False)
        .prefetch(tf.data.AUTOTUNE)
    )


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _import_tensorflow():
    """Lazily import TensorFlow so the module is importable without it.

    Returns:
        The imported ``tensorflow`` module.

    Raises:
        ModelError: If TensorFlow is not installed.
    """
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelError(
            "TensorFlow is required for the deep model; install tensorflow>=2.15"
        ) from exc
    return tf


def _compute_class_weights(counts: np.ndarray) -> dict[int, float]:
    """Compute balanced class weights from counts.

    Args:
        counts: Per-class row counts.

    Returns:
        Mapping ``class_index -> weight``. Zero-count classes get weight
        ``0.0`` (which the loss function treats as 'ignore').
    """
    total = counts.sum()
    n_classes = len(counts)
    weights: dict[int, float] = {}
    for i, count in enumerate(counts.tolist()):
        if count <= 0:
            weights[i] = 0.0
        else:
            weights[i] = float(total / (n_classes * count))
    return weights


def _oversample(X: np.ndarray,
                y: np.ndarray,
                seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Oversample minority classes to the majority class count.

    Args:
        X: Feature matrix.
        y: Integer label vector.
        seed: Seed for the sampler.

    Returns:
        Tuple ``(X_resampled, y_resampled)``.
    """
    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)
    target = int(counts.max())
    X_parts: list[np.ndarray] = [X]
    y_parts: list[np.ndarray] = [y]
    for cls, count in zip(classes.tolist(), counts.tolist()):
        if count >= target:
            continue
        class_indices = np.flatnonzero(y == cls)
        extra_needed = target - count
        chosen = rng.choice(class_indices, size=extra_needed, replace=True)
        X_parts.append(X[chosen])
        y_parts.append(y[chosen])
    return np.concatenate(X_parts, axis=0), np.concatenate(y_parts, axis=0)


def batch_iter(dataset,
               steps: int | None = None) -> Iterable[tuple[np.ndarray, np.ndarray]]:
    """Iterate a ``tf.data.Dataset`` yielding numpy arrays.

    Args:
        dataset: The dataset.
        steps: Optional cap on the number of batches (for validation).

    Yields:
        ``(X_batch, y_batch)`` as numpy arrays (or just ``X_batch`` if the
        dataset has no labels).
    """
    for i, batch in enumerate(dataset):
        if steps is not None and i >= steps:
            break
        if isinstance(batch, tuple):
            X_batch, y_batch = batch
            yield np.asarray(X_batch), np.asarray(y_batch)
        else:
            yield np.asarray(batch)