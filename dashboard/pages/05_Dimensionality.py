# FILE: dashboard/pages/05_Dimensionality.py
"""Dimensionality Reduction page.

Interactive PCA / t-SNE / (optional) UMAP projections of the cleaned
training data, coloured by family.

The page offers:

* a **projection selector** (PCA 2-D, PCA 3-D, t-SNE 2-D, UMAP 2-D if
  ``umap-learn`` is installed);
* a **family filter** sourced from the shared filter state so the plot
  matches the rest of the dashboard;
* a **sample size slider** so the projection stays fast on interactive
  hardware;
* an "About this chart" expander for every projection, sourced from
  :mod:`dashboard.components.explainers`;
* a small **latent-space** panel that runs the autoencoder over the
  same sample and plots reconstruction error per family (per
  ADR-007 — the AE error is the projection target for the deep model).

The page is defensive: if the cleaned training frame is missing, it
renders a placeholder card pointing at ``pipelines/02_clean.py``.

Synopsis objective served: §4.13 page 05 (Dimensionality Reduction) +
§4.3 EDA (PCA 2-D/3-D, t-SNE on 20k) + §4.6 (AE latent projection).

Side effects: reads ``data/processed/train.parquet``; writes to
Streamlit.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.components.card import (
    bullet_list,
    card,
    page_header,
    two_column,
)
from dashboard.components.explainers import get_explainer, render_explainer_expander
from dashboard.components.filters import apply_filters, filter_state
from dashboard.components.plotly_helpers import family_colour_map
from dashboard.theme.cyberpunk import BRAND
from src.utils.logger import get_logger

_LOG = get_logger("dashboard.pages.dimensionality")

# Cap the number of rows loaded from disk — PCA/t-SNE do not need more.
_MAX_ROWS = 30_000


# --------------------------------------------------------------------------- #
# Loaders
# --------------------------------------------------------------------------- #
def _load_train() -> pd.DataFrame | None:
    """Load the cleaned training frame (capped).

    Returns:
        DataFrame or ``None`` if unavailable.
    """
    from config.paths import PATHS

    path = PATHS.data_processed / "train.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("failed reading train", extra={"error": str(exc)})
        return None
    if len(df) > _MAX_ROWS:
        df = df.sample(n=_MAX_ROWS, random_state=1337).reset_index(drop=True)
    return df


def _load_features() -> list[str]:
    """Return the active feature list.

    Returns:
        Ordered feature names.
    """
    try:
        from src.features.registry import load_active_features

        return load_active_features()
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("feature list unavailable", extra={"error": str(exc)})
        return []


# --------------------------------------------------------------------------- #
# Projection builders
# --------------------------------------------------------------------------- #
def _sample_by_family(df: pd.DataFrame,
                      family_column: str = "family",
                      per_family: int = 400) -> pd.DataFrame:
    """Deterministic per-family subsample.

    Args:
        df: Input DataFrame.
        family_column: Family column name.
        per_family: Maximum rows per family.

    Returns:
        Subsampled DataFrame.
    """
    if family_column not in df.columns:
        return df.head(per_family)
    frames: list[pd.DataFrame] = []
    for _, group in df.groupby(family_column, sort=False):
        if len(group) > per_family:
            group = group.sample(n=per_family, random_state=1337)
        frames.append(group)
    if not frames:
        return df.head(0)
    return pd.concat(frames, ignore_index=True)


def _project_pca(df: pd.DataFrame, features: list[str],
                 n_components: int = 2) -> pd.DataFrame | None:
    """Return a PCA projection of ``df``.

    Args:
        df: Input DataFrame.
        features: Feature columns.
        n_components: 2 or 3.

    Returns:
        DataFrame with ``dim_1``/``dim_2``(/``dim_3``) + ``family``.
    """
    try:
        from src.features.pca_tsne import project_pca

        result = project_pca(df, features=features, n_components=n_components)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("PCA failed", extra={"error": str(exc)})
        return None
    return result.frame


def _project_tsne(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    """Return a 2-D t-SNE projection of ``df``.

    Args:
        df: Input DataFrame.
        features: Feature columns.

    Returns:
        DataFrame with ``dim_1``, ``dim_2`` and ``family``.
    """
    try:
        from src.features.pca_tsne import project_tsne

        result = project_tsne(df, features=features, n_components=2)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("t-SNE failed", extra={"error": str(exc)})
        return None
    return result.frame


def _project_umap(df: pd.DataFrame, features: list[str]) -> pd.DataFrame | None:
    """Return a 2-D UMAP projection of ``df``.

    Args:
        df: Input DataFrame.
        features: Feature columns.

    Returns:
        DataFrame with ``dim_1``, ``dim_2`` and ``family``, or ``None`` if
        UMAP is unavailable.
    """
    try:
        from src.features.pca_tsne import is_umap_available, project_umap

        if not is_umap_available():
            return None
        result = project_umap(df, features=features, n_components=2)
    except Exception as exc:  # noqa: BLE001
        _LOG.warning("UMAP failed", extra={"error": str(exc)})
        return None
    return result.frame


# --------------------------------------------------------------------------- #
# Figure factories
# --------------------------------------------------------------------------- #
def _scatter(frames: pd.DataFrame, title: str, three_d: bool = False) -> go.Figure:
    """Return a Plotly scatter coloured by family.

    Args:
        frames: Projection DataFrame.
        title: Figure title.
        three_d: If ``True``, use a 3-D scatter (requires ``dim_3``).

    Returns:
        A Plotly :class:`go.Figure`.
    """
    colours = family_colour_map()
    if three_d and "dim_3" in frames.columns:
        fig = px.scatter_3d(
            frames,
            x="dim_1", y="dim_2", z="dim_3",
            color="family",
            color_discrete_map=colours,
            opacity=0.55,
            title=title,
        )
        fig.update_layout(
            scene={
                "xaxis": {"title": "dim_1", "gridcolor": BRAND.color("grid")},
                "yaxis": {"title": "dim_2", "gridcolor": BRAND.color("grid")},
                "zaxis": {"title": "dim_3", "gridcolor": BRAND.color("grid")},
            },
            height=520,
        )
    else:
        fig = px.scatter(
            frames,
            x="dim_1", y="dim_2",
            color="family",
            color_discrete_map=colours,
            opacity=0.55,
            title=title,
        )
        fig.update_layout(
            xaxis_title="dim_1", yaxis_title="dim_2", height=460,
        )
    fig.update_layout(template="ceda")
    return fig


# --------------------------------------------------------------------------- #
# AE latent panel
# --------------------------------------------------------------------------- #
def _render_ae_panel(df: pd.DataFrame, features: list[str]) -> None:
    """Render the autoencoder reconstruction-error-by-family panel.

    Args:
        df: Sampled DataFrame.
        features: Feature columns.

    Side effects:
        Writes to Streamlit.
    """
    st.markdown(
        f"<h3 style='margin:24px 0 8px 0;font-size:16px;font-weight:600;'>"
        f"Autoencoder reconstruction error</h3>",
        unsafe_allow_html=True,
    )
    try:
        from src.deep.train import load_deep_models

        loaded = load_deep_models()
        X = df[features].astype("float32").fillna(0.0).to_numpy()
        errors = loaded.autoencoder.reconstruction_error(X)
    except Exception as exc:  # noqa: BLE001
        st.info(
            "The autoencoder is not available yet — train it with "
            "`pipelines/06_train_deep.py` to populate this panel.\n\n"
            f"`{type(exc).__name__}: {exc}`"
        )
        return
    work = df.copy()
    work["ae_error"] = errors
    family_col = "family" if "family" in work.columns else None
    fig = px.box(
        work,
        x=family_col, y="ae_error",
        color=family_col,
        color_discrete_map=family_colour_map(),
        points=False,
        title="Reconstruction error per family (higher = more anomalous)",
    )
    fig.update_layout(
        template="ceda", height=380,
        xaxis_title="Family", yaxis_title="Reconstruction error (MSE)",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)
    explainer = get_explainer("dimensionality.ae_error")
    if explainer is not None:
        render_explainer_expander(explainer)


# --------------------------------------------------------------------------- #
# Render
# --------------------------------------------------------------------------- #
def render() -> None:
    """Render the Dimensionality Reduction page.

    Side effects:
        Writes to the current Streamlit app.
    """
    page_header(
        "PCA projections",
        "DATA VISUALIZATION",
        "Explore 2D and 3D projections to see how traffic families group together.",
    )

    df = _load_train()
    features = _load_features()
    if df is None:
        card(
            title="Cleaned training data not found",
            subtitle="Run pipelines/02_clean.py first",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "This page reads <code>data/processed/train.parquet</code>. "
                "Produce it with the cleaning pipeline, then reload.</p>"
            ),
        )
        return
    if not features:
        card(
            title="Feature set not available",
            subtitle="Run pipelines/04_features.py first",
            body_markdown=(
                f"<p style='color:{BRAND.color('text_muted')};font-size:13px;'>"
                "The projection needs a frozen feature set. Publish one with "
                "the feature pipeline, then reload.</p>"
            ),
        )
        return

    present = [f for f in features if f in df.columns]
    if not present:
        st.warning("No active feature is present in the training frame.")
        return

    # Apply cross-page filters.
    df = apply_filters(df, filter_state())

    controls_left, controls_right = two_column(0.6, 0.4)
    with controls_left:
        method = st.selectbox(
            "Projection",
            options=["PCA (2-D)", "PCA (3-D)", "t-SNE (2-D)", "UMAP (2-D)"],
            index=0,
        )
    with controls_right:
        per_family = st.slider(
            "Rows per family", min_value=100, max_value=2000,
            value=400, step=100,
        )

    sample = _sample_by_family(df, per_family=per_family)

    frames: pd.DataFrame | None = None
    title = ""
    three_d = False
    if method == "PCA (2-D)":
        frames = _project_pca(sample, present, n_components=2)
        title = "PCA — 2 components"
    elif method == "PCA (3-D)":
        frames = _project_pca(sample, present, n_components=3)
        title = "PCA — 3 components"
        three_d = True
    elif method == "t-SNE (2-D)":
        frames = _project_tsne(sample, present)
        title = "t-SNE — 2 components"
    elif method == "UMAP (2-D)":
        frames = _project_umap(sample, present)
        title = "UMAP — 2 components"
        if frames is None:
            st.info(
                "UMAP is not available. Install `umap-learn` to enable this "
                "projection, or pick another option."
            )

    if frames is not None and not frames.empty:
        fig = _scatter(frames, title, three_d=three_d)
        st.plotly_chart(fig, use_container_width=True, theme=None)
        explainer = get_explainer(
            "dimensionality.pca" if method.startswith("PCA")
            else "dimensionality.tsne" if method.startswith("t-SNE")
            else "dimensionality.umap"
        )
        if explainer is not None:
            render_explainer_expander(explainer)
        st.caption(
            f"Projected {len(frames):,} rows from {len(present)} active "
            f"features across {frames['family'].nunique() if 'family' in frames else '?'} families."
        )
    else:
        st.info("Projection returned no points — try a larger sample.")

    _render_ae_panel(sample, present)

    with st.expander("What to look for", expanded=False):
        bullet_list(
            [
                "**Clean clusters per family** → the current feature set separates the families well.",
                "**Overlapping clusters** → either the features are insufficient for those families or the model needs sequence information (the deep model).",
                "**t-SNE topology changes with perplexity** → do not over-interpret t-SNE distances; use it only for cluster shape.",
                "**UMAP cluster sizes** → treat them as indicative; UMAP does not preserve global distances.",
                "**Autoencoder error panel** → the benign family should have the lowest median error. Families above the benign p99.5 are the ones the anomaly layer will flag first.",
            ],
            style="muted",
        )


__all__ = ["render"]