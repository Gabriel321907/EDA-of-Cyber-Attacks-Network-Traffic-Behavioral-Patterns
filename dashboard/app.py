# FILE: dashboard/app.py
"""Streamlit entry point for the CybersecurityEDA dashboard.

Runs ``streamlit run dashboard/app.py``. Responsibilities:

* register the professional Plotly template (``dashboard.theme.cyberpunk``),
* inject the global CSS,
* render the custom sidebar rail (logo, navigation, active filter summary,
  version info),
* dispatch to the selected page in ``dashboard/pages/``.

The app is a *thin* shell — every page is a standalone module under
``dashboard/pages/`` that exposes a ``render()`` function. This keeps the
app importable without loading Streamlit's page runtime and makes pages
testable in isolation.

The sidebar is built from a small declarative registry (``_PAGES``) so
adding a page is a one-line change. Filter state is owned by
:mod:`dashboard.components.filters` and persists across pages through
``st.session_state``.

Synopsis objective served: §4.13 dashboard entry + §5 (design system).

Side effects: writes to the current Streamlit app on every render.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Callable

import streamlit as st

from dashboard.components.filters import sidebar_filters
from dashboard.theme.cyberpunk import (
    BRAND,
    inject_into_streamlit,
    register_plotly_template,
)


# --------------------------------------------------------------------------- #
# Page registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Page:
    """One navigable page.

    Attributes:
        key: Stable identifier used as the session key.
        title: Human title shown in the sidebar.
        module: Dotted module path providing ``render()``.
        icon: Optional short icon glyph.
        group: Sidebar section for this page.
    """

    key: str
    title: str
    module: str
    icon: str = "•"
    group: str = "DATA & EXPLORATION"


_PAGES: tuple[Page, ...] = (
    Page("overview", "Overview", "dashboard.pages.01_Overview", "01", "START"),
    Page("ingest", "Data quality", "dashboard.pages.02_Ingest_Quality", "02"),
    Page(
        "univariate",
        "EDA: distributions & relationships",
        "dashboard.pages.03_Univariate_Bivariate",
        "03",
    ),
    Page("correlation", "Feature analysis", "dashboard.pages.04_Correlation_Selection", "04"),
    Page("dimensionality", "PCA projections", "dashboard.pages.05_Dimensionality", "05"),
    Page("signatures", "Attack patterns", "dashboard.pages.06_Signatures", "06"),
    Page(
        "model_lab",
        "Model performance",
        "dashboard.pages.07_Model_Lab",
        "07",
        "MACHINE LEARNING",
    ),
    Page(
        "console",
        "Test a prediction",
        "dashboard.pages.08_Prediction_Console",
        "08",
        "DETECTION",
    ),
    Page(
        "live",
        "Live monitoring",
        "dashboard.pages.09_Live_Monitor",
        "09",
        "DETECTION",
    ),
)


# --------------------------------------------------------------------------- #
# Lifecycle
# --------------------------------------------------------------------------- #
def _configure_page() -> None:
    """Set the Streamlit page config once per session.

    Side effects:
        Calls ``st.set_page_config``.
    """
    st.set_page_config(
        page_title="CybersecurityEDA",
        page_icon="🛡",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def _ensure_bootstrap() -> None:
    """Run one-time setup: template registration and CSS injection.

    Side effects:
        Registers the Plotly template, injects the CSS, initialises the
        session state keys used by the app.
    """
    register_plotly_template()
    inject_into_streamlit()
    if "_ceda_initialised" not in st.session_state:
        st.session_state["_ceda_initialised"] = True
    if "ceda.page" not in st.session_state:
        st.session_state["ceda.page"] = _PAGES[0].key


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
def _sidebar() -> Page:
    """Render the custom sidebar rail and return the active page.

    Returns:
        The selected :class:`Page`.
    """
    st.sidebar.markdown(
        f"<div style='display:flex;flex-direction:column;gap:2px;"
        f"padding:8px 0 16px 0;'>"
        f"<div style='font-size:17px;font-weight:700;letter-spacing:0.01em;"
        f"color:{BRAND.color('text')};'>CybersecurityEDA</div>"
        f"<div style='font-size:12px;color:{BRAND.color('text_muted')};'>"
        f"Data exploration and machine learning</div>"
        f"</div>",
        unsafe_allow_html=True,
    )

    keys = [p.key for p in _PAGES]
    current = st.session_state.get("ceda.page", keys[0])
    if current not in keys:
        current = keys[0]
        st.session_state["ceda.page"] = current

    active_group = ""
    for page in _PAGES:
        if page.group != active_group:
            active_group = page.group
            st.sidebar.markdown(
                f"<div class='ceda-nav-group'>{active_group}</div>",
                unsafe_allow_html=True,
            )
        selected = page.key == current
        label = f"{page.icon}   {page.title}"
        if st.sidebar.button(
            label,
            key=f"ceda.nav.{page.key}",
            use_container_width=True,
            type="primary" if selected else "secondary",
        ):
            st.session_state["ceda.page"] = page.key
            st.rerun()

    st.sidebar.markdown("---")
    sidebar_filters()

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"<div style='font-size:10px;color:{BRAND.color('text_subtle')};"
        f"line-height:1.5;'>"
        f"Cybersecurity analytics · v0.1.0"
        f"</div>",
        unsafe_allow_html=True,
    )
    return next(p for p in _PAGES if p.key == st.session_state["ceda.page"])


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #
def _dispatch(page: Page) -> None:
    """Import ``page.module`` and call its ``render()`` function.

    Args:
        page: The page to render.

    Raises:
        RuntimeError: If the module has no ``render`` function.
    """
    try:
        module = importlib.import_module(page.module)
    except ImportError as exc:
        st.error(f"Page module not found: {page.module} ({exc})")
        return
    render_fn: Callable[[], None] | None = getattr(module, "render", None)
    if render_fn is None:
        raise RuntimeError(f"{page.module} has no render() function")
    render_fn()


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    """Streamlit entry point.

    Side effects:
        Writes to the current Streamlit app.
    """
    _configure_page()
    _ensure_bootstrap()
    page = _sidebar()
    try:
        _dispatch(page)
    except Exception as exc:  # noqa: BLE001
        st.error(
            f"Page **{page.title}** failed to render: `{type(exc).__name__}: {exc}`"
        )
        with st.expander("Traceback"):
            import traceback

            st.code(traceback.format_exc(), language="text")


if __name__ == "__main__":
    main()