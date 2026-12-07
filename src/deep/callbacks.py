# FILE: src/deep/callbacks.py
"""Keras callbacks for the deep models.

Provides:

* :func:`make_early_stopping` — EarlyStopping on ``val_macro_f1`` (Keras
  cannot compute macro-F1 itself, so the model is compiled with a
  ``MacroF1Callback`` that computes and logs ``val_macro_f1`` after each
  epoch).
* :class:`MacroF1Callback` — computes macro-F1 on the validation set after
  every epoch, writes it into ``logs`` so ``EarlyStopping`` and
  ``ModelCheckpoint`` can monitor it, and keeps the best value.
* :func:`make_reduce_lr_on_plateau` — ReduceLROnPlateau on
  ``val_macro_f1``.
* :func:`make_checkpoint` — ModelCheckpoint on ``val_macro_f1``.
* :func:`make_history_plot_callback` — optional callback that appends
  per-epoch metrics to a list so the trainer can draw curves without
  reloading the History object.

All callbacks are deterministic; none of them mutate the model weights
beyond what Keras itself does.

Synopsis objective served: §4.6 Deep — early stopping on val macro-F1.

Side effects: ``MacroF1Callback`` calls ``model.predict`` on the
validation dataset once per epoch (read-only). ``ModelCheckpoint`` writes
weight files under the given directory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from src.utils.logger import get_logger
from src.utils.validate import ModelError

_LOG = get_logger("deep.callbacks")

try:
    import tensorflow as _tensorflow
except ImportError:
    class _CallbackBase:
        def __init__(self) -> None:
            self.model: Any = None
            self.params: dict[str, Any] = {}
else:
    _CallbackBase = _tensorflow.keras.callbacks.Callback


# --------------------------------------------------------------------------- #
# Macro-F1 callback
# --------------------------------------------------------------------------- #
class MacroF1Callback(_CallbackBase):
    """Keras callback that logs ``val_macro_f1`` after every epoch.

    Keras' built-in metrics do not include macro-F1 (multi-class, average
    over classes). This callback computes it from the validation dataset
    and injects the value into ``logs["val_macro_f1"]`` so that
    ``EarlyStopping``, ``ModelCheckpoint`` and ``ReduceLROnPlateau`` can
    all monitor it with ``monitor="val_macro_f1"``.

    Args:
        val_dataset: ``tf.data.Dataset`` of ``(X_val, y_val)`` batches.
        n_classes: Number of classes (used to build the confusion matrix).
        every_n_epochs: Compute macro-F1 every N epochs (default 1).
        name: Callback name (defaults to ``"macro_f1"``).

    Attributes:
        history: Dict of per-epoch ``{"epoch": int, "val_macro_f1": float}``
            for post-hoc plotting.
    """

    def __init__(self,
                 val_dataset: Any,
                 n_classes: int,
                 every_n_epochs: int = 1,
                 name: str = "macro_f1") -> None:
        super().__init__()
        self.val_dataset = val_dataset
        self.n_classes = int(n_classes)
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.name = name
        self.history: list[dict[str, float]] = []

    def _compute_macro_f1(self, model: Any) -> float:
        """Return macro-F1 for the current model on the validation set.

        Args:
            model: The Keras model.

        Returns:
            Macro-averaged F1 in ``[0, 1]``.
        """
        y_true_batches: list[np.ndarray] = []
        y_pred_batches: list[np.ndarray] = []
        for batch in self.val_dataset:
            if isinstance(batch, tuple):
                X_batch, y_batch = batch
                preds = model.predict(X_batch, verbose=0)
                y_true_batches.append(np.asarray(y_batch))
                y_pred_batches.append(np.argmax(np.asarray(preds), axis=-1))
        if not y_true_batches:
            return 0.0
        y_true = np.concatenate(y_true_batches)
        y_pred = np.concatenate(y_pred_batches)
        if y_true.size == 0:
            return 0.0
        # Manual one-vs-rest F1 to avoid a sklearn dependency in the hot path.
        f1_scores: list[float] = []
        for c in range(self.n_classes):
            tp = int(np.sum((y_pred == c) & (y_true == c)))
            fp = int(np.sum((y_pred == c) & (y_true != c)))
            fn = int(np.sum((y_pred != c) & (y_true == c)))
            precision = tp / (tp + fp) if tp + fp > 0 else 0.0
            recall = tp / (tp + fn) if tp + fn > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0
            f1_scores.append(float(f1))
        return float(np.mean(f1_scores)) if f1_scores else 0.0

    # ------------------------------------------------------------------ #
    # Keras callback protocol (duck-typed)
    # ------------------------------------------------------------------ #
    def set_model(self, model: Any) -> None:
        """Keras hook: called before training.

        Args:
            model: The Keras model.
        """
        self.model = model

    def set_params(self, params: dict | None) -> None:
        """Keras hook: called with the training params.

        Args:
            params: Keras training params dict.
        """
        self.params = params or {}

    def on_epoch_end(self, epoch: int, logs: dict | None = None) -> None:
        """Compute ``val_macro_f1`` and inject it into ``logs``.

        Args:
            epoch: Zero-indexed epoch number.
            logs: Mutable Keras metrics dict.
        """
        if logs is None:
            logs = {}
        if (epoch + 1) % self.every_n_epochs != 0:
            return
        model = getattr(self, "model", None)
        if model is None:
            return
        try:
            f1 = self._compute_macro_f1(model)
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("macro-f1 callback failed", extra={"error": str(exc)})
            return
        logs["val_macro_f1"] = f1
        self.history.append({"epoch": int(epoch + 1), "val_macro_f1": float(f1)})
        _LOG.debug("macro-f1 logged", extra={"epoch": epoch + 1, "val_macro_f1": f1})


# --------------------------------------------------------------------------- #
# Factory helpers
# --------------------------------------------------------------------------- #
def make_early_stopping(monitor: str = "val_macro_f1",
                        mode: str = "max",
                        patience: int = 5,
                        min_delta: float = 1.0e-4,
                        restore_best_weights: bool = True) -> Any:
    """Return a configured :class:`tf.keras.callbacks.EarlyStopping`.

    Args:
        monitor: Metric to monitor (default ``val_macro_f1``).
        mode: ``"max"`` or ``"min"``.
        patience: Epochs with no improvement before stopping.
        min_delta: Minimum improvement to count as progress.
        restore_best_weights: Restore best weights on stop.

    Returns:
        Configured Keras callback.

    Raises:
        ModelError: If TensorFlow is unavailable.
    """
    tf = _import_tensorflow()
    try:
        return tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            mode=mode,
            patience=int(patience),
            min_delta=float(min_delta),
            restore_best_weights=bool(restore_best_weights),
            verbose=1,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed creating EarlyStopping: {exc}") from exc


def make_reduce_lr_on_plateau(monitor: str = "val_macro_f1",
                              mode: str = "max",
                              factor: float = 0.5,
                              patience: int = 2,
                              min_lr: float = 1.0e-6) -> Any:
    """Return a configured :class:`tf.keras.callbacks.ReduceLROnPlateau`.

    Args:
        monitor: Metric to monitor.
        mode: ``"max"`` or ``"min"``.
        factor: Multiplicative factor applied on plateau.
        patience: Epochs without improvement before reducing LR.
        min_lr: Floor for the learning rate.

    Returns:
        Configured Keras callback.

    Raises:
        ModelError: If TensorFlow is unavailable.
    """
    tf = _import_tensorflow()
    try:
        return tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            mode=mode,
            factor=float(factor),
            patience=int(patience),
            min_lr=float(min_lr),
            verbose=1,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed creating ReduceLROnPlateau: {exc}") from exc


def make_checkpoint(filepath: Path,
                    monitor: str = "val_macro_f1",
                    mode: str = "max",
                    save_best_only: bool = True) -> Any:
    """Return a configured :class:`tf.keras.callbacks.ModelCheckpoint`.

    Args:
        filepath: Destination weight file path. Parent directories are
            created.
        monitor: Metric to monitor.
        mode: ``"max"`` or ``"min"``.
        save_best_only: Only save when the metric improves.

    Returns:
        Configured Keras callback.

    Raises:
        ModelError: If TensorFlow is unavailable.

    Side effects:
        Creates the parent directory of ``filepath``.
    """
    tf = _import_tensorflow()
    filepath.parent.mkdir(parents=True, exist_ok=True)
    try:
        return tf.keras.callbacks.ModelCheckpoint(
            filepath=str(filepath),
            monitor=monitor,
            mode=mode,
            save_best_only=bool(save_best_only),
            save_weights_only=True,
            verbose=1,
        )
    except Exception as exc:  # noqa: BLE001
        raise ModelError(f"failed creating ModelCheckpoint: {exc}") from exc


# --------------------------------------------------------------------------- #
# History capture
# --------------------------------------------------------------------------- #
@dataclass
class HistoryRecorder:
    """Simple object used to accumulate per-epoch metrics across callbacks.

    Attributes:
        epochs: List of recorded epoch dicts.
    """

    epochs: list[dict[str, float]] = field(default_factory=list)

    def record(self, epoch: int, logs: dict[str, float]) -> None:
        """Append a per-epoch record.

        Args:
            epoch: Zero-indexed epoch number.
            logs: Metrics dict from Keras.
        """
        clean = {
            str(k): float(v)
            for k, v in (logs or {}).items()
            if isinstance(v, (int, float))
        }
        clean["epoch"] = float(epoch + 1)
        self.epochs.append(clean)

    def as_series(self, key: str) -> tuple[list[int], list[float]]:
        """Return ``(epochs, values)`` for one metric key.

        Args:
            key: Metric key.

        Returns:
            Tuple of (list of int epochs, list of float values). Both
            empty if the key was not recorded.
        """
        xs: list[int] = []
        ys: list[float] = []
        for entry in self.epochs:
            if key in entry:
                xs.append(int(entry["epoch"]))
                ys.append(float(entry[key]))
        return xs, ys


# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
def _import_tensorflow():
    """Lazy-import TensorFlow.

    Returns:
        The imported module.

    Raises:
        ModelError: If TensorFlow is not installed.
    """
    try:
        import tensorflow as tf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ModelError(
            "TensorFlow is required for callbacks; install tensorflow>=2.15"
        ) from exc
    return tf


# --------------------------------------------------------------------------- #
# Convenience aggregator
# --------------------------------------------------------------------------- #
def build_default_callbacks(val_dataset: Any,
                            n_classes: int,
                            checkpoint_path: Path | None = None,
                            patience: int = 5) -> tuple[list[Any], MacroF1Callback]:
    """Assemble the standard callback stack.

    Args:
        val_dataset: Validation ``tf.data.Dataset`` of ``(X, y)``.
        n_classes: Number of classes.
        checkpoint_path: Optional checkpoint file path.
        patience: Early-stopping patience.

    Returns:
        Tuple ``(callbacks_list, macro_f1_callback)``. The macro-F1
        callback is returned separately so the trainer can read
        ``macro_f1_callback.history`` for the training result.
    """
    macro = MacroF1Callback(val_dataset=val_dataset, n_classes=n_classes)
    callbacks: list[Any] = [
        macro,
        make_early_stopping(patience=patience),
        make_reduce_lr_on_plateau(),
    ]
    if checkpoint_path is not None:
        callbacks.append(make_checkpoint(checkpoint_path))
    return callbacks, macro