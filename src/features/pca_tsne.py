# FILE: src/features/pca_tsne.py
"""Dimensionality-reduction helpers (PCA, t-SNE, optional UMAP).

Consumed by:

* the EDA gallery (``src.eda.gallery``) for the 2-D / 3-D scatter plots,
* the deep model's latent-space projection (``src.deep.evaluate``),
* the dashboard page *Dimensionality Reduction* (§4.13 page 05).

All methods return a tidy DataFrame with columns ``dim_1 ... dim_N`` plus
any passthrough columns the caller asked to preserve (typically ``label``
and ``family``). Sampling is deterministic and seeded; the projector
classes are lightweight (no auto-fitting inside the returned data) so the
caller can export figures without any state.

Synopsis objective served: §4.3 EDA (PCA 2-D + 3-D, t-SNE on 20k sample,
optional UMAP) + §4.13 page 05.

Side effects: none (all functions return new objects).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from src.utils.logger import get_logger
from src.utils.timer import Timer
from src.utils.validate import FeatureError

_LOG = get_logger("features.pca_tsne")


# --------------------------------------------------------------------------- #
# Result dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ProjectionResult:
    """Container for a low-dimensional projection.

    Attributes:
        frame: DataFrame with ``dim_1 ... dim_N`` plus passthrough columns.
        method: One of ``"pca"``, ``"tsne"``, ``"umap"``.
        explained_variance: List of explained-variance ratios (PCA only).
        n_features_in: Number of input features.
        n_samples: Number of projected rows.
        random_state: Seed used.
        elapsed_seconds: Wall-clock cost.
        extra: Optional metadata (e.g. UMAP hyperparameters).
    """

    frame: pd.DataFrame = field(default_factory=pd.DataFrame)
    method: str = ""
    explained_variance: list[float] = field(default_factory=list)
    n_features_in: int = 0
    n_samples: int = 0
    random_state: int = 1337
    elapsed_seconds: float = 0.0
    extra: dict[str, object] = field(default_factory=dict)

    def as_report(self) -> dict[str, object]:
        """Return a JSON-serialisable summary of the projection.

        Returns:
            Dict without the full frame (which can be large).
        """
        return {
            "method": self.method,
            "explained_variance": list(self.explained_variance),
            "n_features_in": int(self.n_features_in),
            "n_samples": int(self.n_samples),
            "random_state": int(self.random_state),
            "elapsed_seconds": float(self.elapsed_seconds),
            "extra": dict(self.extra),
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _prepare_matrix(df: pd.DataFrame,
                    features: Iterable[str],
                    max_rows: int | None,
                    random_state: int) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Subset, sample, and return a finite float32 matrix.

    Args:
        df: Input DataFrame.
        features: Feature columns.
        max_rows: If set, deterministic subsample cap.
        random_state: Seed for the subsample.

    Returns:
        Tuple ``(working_df, matrix, features)``. ``working_df`` preserves
        the original index of the sampled rows.

    Raises:
        FeatureError: If no usable feature exists.
    """
    present = [f for f in features if f in df.columns]
    if not present:
        raise FeatureError("no requested feature present in DataFrame")
    working = df
    if max_rows is not None and len(df) > max_rows:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(df.index.to_numpy(), size=max_rows, replace=False)
        working = df.loc[np.sort(idx)]
    matrix = working[present].astype("float32")
    matrix = matrix.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return working, matrix.to_numpy(), present


def _passthrough(df: pd.DataFrame,
                 columns: Iterable[str],
                 index: pd.Index) -> pd.DataFrame:
    """Extract passthrough columns aligned to ``index``.

    Args:
        df: Source DataFrame.
        columns: Optional passthrough column names.
        index: Index to align on.

    Returns:
        DataFrame with the requested columns (empty if none).
    """
    present = [c for c in columns if c in df.columns]
    if not present:
        return pd.DataFrame(index=index)
    return df.loc[index, present]


# --------------------------------------------------------------------------- #
# PCA
# --------------------------------------------------------------------------- #
def project_pca(df: pd.DataFrame,
                features: Iterable[str],
                n_components: int = 3,
                passthrough: Iterable[str] = ("label", "family"),
                max_rows: int | None = None,
                random_state: int = 1337) -> ProjectionResult:
    """Project ``df`` to ``n_components`` principal components.

    Args:
        df: Input DataFrame.
        features: Feature columns (missing ones are silently ignored).
        n_components: Number of components to keep (2 or 3 for plotting).
        passthrough: Columns to carry through alongside the components.
        max_rows: Optional subsample cap.
        random_state: Seed.

    Returns:
        A populated :class:`ProjectionResult`. ``explained_variance`` holds
        the ratio for each component.

    Raises:
        FeatureError: If projection fails or no features are available.
    """
    if n_components < 1:
        raise FeatureError(f"n_components must be >= 1; got {n_components}")
    working, matrix, present = _prepare_matrix(df, features, max_rows, random_state)
    n_components = min(n_components, matrix.shape[1])
    with Timer("features.pca") as t:
        try:
            model = PCA(n_components=n_components, random_state=random_state)
            projected = model.fit_transform(matrix)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"PCA failed: {exc}") from exc
    dims = pd.DataFrame(
        projected.astype("float32"),
        columns=[f"dim_{i + 1}" for i in range(n_components)],
        index=working.index,
    )
    passthrough_df = _passthrough(working, passthrough, working.index)
    frame = pd.concat([dims, passthrough_df], axis=1)
    return ProjectionResult(
        frame=frame,
        method="pca",
        explained_variance=[float(v) for v in model.explained_variance_ratio_],
        n_features_in=int(matrix.shape[1]),
        n_samples=int(matrix.shape[0]),
        random_state=int(random_state),
        elapsed_seconds=float(t.elapsed or 0.0),
        extra={"features_used": present},
    )


# --------------------------------------------------------------------------- #
# t-SNE
# --------------------------------------------------------------------------- #
def project_tsne(df: pd.DataFrame,
                 features: Iterable[str],
                 n_components: int = 2,
                 perplexity: float = 30.0,
                 passthrough: Iterable[str] = ("label", "family"),
                 max_rows: int | None = 20_000,
                 random_state: int = 1337,
                 n_iter: int = 1000) -> ProjectionResult:
    """Project ``df`` using t-SNE.

    Args:
        df: Input DataFrame.
        features: Feature columns.
        n_components: 2 or 3.
        perplexity: t-SNE perplexity (must be < n_samples).
        passthrough: Columns to carry through.
        max_rows: Sub-sample cap (t-SNE is O(n²)); 20k default per synopsis.
        random_state: Seed.
        n_iter: Iteration budget.

    Returns:
        A populated :class:`ProjectionResult`. ``explained_variance`` is
        empty (t-SNE has none).

    Raises:
        FeatureError: If t-SNE fails or inputs are too small.
    """
    if n_components not in (2, 3):
        raise FeatureError(f"t-SNE n_components must be 2 or 3; got {n_components}")
    working, matrix, present = _prepare_matrix(df, features, max_rows, random_state)
    if matrix.shape[0] < 4:
        raise FeatureError(
            f"t-SNE needs at least 4 samples; got {matrix.shape[0]}"
        )
    perplexity = min(perplexity, max(2.0, float(matrix.shape[0] - 1) / 3.0))
    with Timer("features.tsne") as t:
        try:
            model = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                random_state=random_state,
                n_iter=n_iter,
                init="pca",
                learning_rate="auto",
                n_jobs=-1,
            )
            projected = model.fit_transform(matrix)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"t-SNE failed: {exc}") from exc
    dims = pd.DataFrame(
        projected.astype("float32"),
        columns=[f"dim_{i + 1}" for i in range(n_components)],
        index=working.index,
    )
    passthrough_df = _passthrough(working, passthrough, working.index)
    frame = pd.concat([dims, passthrough_df], axis=1)
    return ProjectionResult(
        frame=frame,
        method="tsne",
        explained_variance=[],
        n_features_in=int(matrix.shape[1]),
        n_samples=int(matrix.shape[0]),
        random_state=int(random_state),
        elapsed_seconds=float(t.elapsed or 0.0),
        extra={
            "features_used": present,
            "perplexity": perplexity,
            "n_iter": int(n_iter),
        },
    )


# --------------------------------------------------------------------------- #
# UMAP (optional)
# --------------------------------------------------------------------------- #
def project_umap(df: pd.DataFrame,
                 features: Iterable[str],
                 n_components: int = 2,
                 n_neighbors: int = 15,
                 min_dist: float = 0.1,
                 passthrough: Iterable[str] = ("label", "family"),
                 max_rows: int | None = 20_000,
                 random_state: int = 1337) -> ProjectionResult:
    """Project ``df`` using UMAP if the package is installed.

    Args:
        df: Input DataFrame.
        features: Feature columns.
        n_components: Target dimensionality.
        n_neighbors: UMAP neighbourhood size.
        min_dist: UMAP ``min_dist``.
        passthrough: Columns to carry through.
        max_rows: Optional subsample cap.
        random_state: Seed.

    Returns:
        A populated :class:`ProjectionResult`.

    Raises:
        FeatureError: If UMAP is not installed or the projection fails.
    """
    try:
        import umap  # type: ignore[import-not-found]
    except ImportError as exc:
        raise FeatureError(
            "UMAP is not installed; add 'umap-learn' to requirements.txt to use it"
        ) from exc
    working, matrix, present = _prepare_matrix(df, features, max_rows, random_state)
    if matrix.shape[0] < 5:
        raise FeatureError(f"UMAP needs at least 5 samples; got {matrix.shape[0]}")
    with Timer("features.umap") as t:
        try:
            model = umap.UMAP(
                n_components=n_components,
                n_neighbors=n_neighbors,
                min_dist=min_dist,
                random_state=random_state,
            )
            projected = model.fit_transform(matrix)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"UMAP failed: {exc}") from exc
    dims = pd.DataFrame(
        projected.astype("float32"),
        columns=[f"dim_{i + 1}" for i in range(n_components)],
        index=working.index,
    )
    passthrough_df = _passthrough(working, passthrough, working.index)
    frame = pd.concat([dims, passthrough_df], axis=1)
    return ProjectionResult(
        frame=frame,
        method="umap",
        explained_variance=[],
        n_features_in=int(matrix.shape[1]),
        n_samples=int(matrix.shape[0]),
        random_state=int(random_state),
        elapsed_seconds=float(t.elapsed or 0.0),
        extra={
            "features_used": present,
            "n_neighbors": int(n_neighbors),
            "min_dist": float(min_dist),
        },
    )


def is_umap_available() -> bool:
    """Return whether ``umap-learn`` can be imported.

    Returns:
        Boolean flag.
    """
    try:
        import umap  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return False
    return True