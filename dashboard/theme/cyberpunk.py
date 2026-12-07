# FILE: dashboard/theme/cyberpunk.py
"""Professional analytics design system for the CybersecurityEDA dashboard.

**Note on filename (ADR-000):** the file is named ``cyberpunk.py`` to
preserve the §3 tree, but the design system implemented here is
**professional / corporate**, not cyberpunk.

Provides:

* :data:`PALETTE` — clean light surfaces, slate text, and restrained blue,
  teal, and semantic accents.
* :data:`FONT_STACK` — Inter for body, IBM Plex Sans for headings,
  JetBrains Mono for data / numbers.
* :data:`SPACING` — 4/8/12/16/24/32 px spacing scale.
* :class:`Brand` — a small container of colours, fonts and radii used by
  the CSS, the Plotly template and the components.
* :func:`register_plotly_template` — registers a Plotly template named
  ``"ceda"`` (used by every chart in the dashboard).
* :func:`get_global_css` — returns the CSS string injected by
  ``dashboard/app.py``. It hides Streamlit chrome, sets typography,
  applies consistent spacing and cards, and respects
  ``prefers-reduced-motion``.
* :func:`plotly_palette` — the ordered categorical colour cycle for
  multi-family plots.

Synopsis objective served: §5 (design system — professional restyle) and
user requirement "professional and understandable interface".

Side effects: :func:`register_plotly_template` registers a Plotly
template (idempotent).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import plotly.graph_objects as go
import plotly.io as pio


# --------------------------------------------------------------------------- #
# Palette
# --------------------------------------------------------------------------- #
PALETTE: Final[dict[str, str]] = {
    # surfaces
    "bg": "#F4F7FA",
    "panel": "#FFFFFF",
    "panel_alt": "#F7F9FC",
    "grid": "#E8EDF3",
    "border": "#D8E0E8",
    # text
    "text": "#1C2B3A",
    "text_muted": "#526477",
    "text_subtle": "#748497",
    # semantic
    "primary": "#2563B8",
    "primary_dim": "#1E4F91",
    "positive": "#21805A",
    "warning": "#9A6700",
    "danger": "#B42318",
    "info": "#087E8B",
    "neutral": "#64748B",
    # chart accents
    "accent_1": "#2563B8",
    "accent_2": "#087E8B",
    "accent_3": "#64748B",
    "accent_4": "#B7791F",
    "accent_5": "#B42318",
    "accent_6": "#6B4EAA",
    "accent_7": "#21805A",
    "accent_8": "#C05621",
}

# Verdict colours (dashboard-only semantics, must match the professional spec).
VERDICT_COLORS: Final[dict[str, str]] = {
    "BENIGN": PALETTE["positive"],
    "SUSPICIOUS": PALETTE["warning"],
    "MALICIOUS": PALETTE["danger"],
}

# Family colours — one hue per canonical family, chosen for accessibility.
FAMILY_COLORS: Final[dict[str, str]] = {
    "benign": PALETTE["neutral"],
    "brute_force": PALETTE["accent_4"],
    "dos": PALETTE["accent_8"],
    "ddos": PALETTE["accent_5"],
    "web": PALETTE["accent_6"],
    "infiltration": PALETTE["accent_2"],
    "botnet": PALETTE["accent_7"],
    "heartbleed": PALETTE["accent_1"],
}

# Ordered cycle used by Plotly for categorical traces.
_CATEGORICAL_CYCLE: Final[tuple[str, ...]] = (
    PALETTE["accent_1"],
    PALETTE["accent_2"],
    PALETTE["accent_3"],
    PALETTE["accent_4"],
    PALETTE["accent_5"],
    PALETTE["accent_6"],
    PALETTE["accent_7"],
    PALETTE["accent_8"],
)


# --------------------------------------------------------------------------- #
# Typography
# --------------------------------------------------------------------------- #
FONT_STACK: Final[dict[str, str]] = {
    "body": (
        "'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', "
        "Roboto, 'Helvetica Neue', Arial, sans-serif"
    ),
    "heading": (
        "'IBM Plex Sans', 'Inter', -apple-system, BlinkMacSystemFont, "
        "'Segoe UI', sans-serif"
    ),
    "mono": (
        "'JetBrains Mono', 'IBM Plex Mono', 'SF Mono', "
        "Menlo, Consolas, 'Courier New', monospace"
    ),
}

# Google Fonts import for the fonts declared above.
GOOGLE_FONTS_IMPORT: Final[str] = (
    "@import url('https://fonts.googleapis.com/css2?"
    "family=Inter:wght@400;500;600;700&"
    "family=IBM+Plex+Sans:wght@500;600;700&"
    "family=JetBrains+Mono:wght@400;500;600&display=swap');"
)


# --------------------------------------------------------------------------- #
# Spacing
# --------------------------------------------------------------------------- #
SPACING: Final[dict[str, str]] = {
    "xs": "4px",
    "sm": "8px",
    "md": "12px",
    "lg": "16px",
    "xl": "24px",
    "xxl": "32px",
}


# --------------------------------------------------------------------------- #
# Brand dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Brand:
    """Immutable snapshot of the design system tokens.

    Attributes:
        palette: The colour palette.
        fonts: The font stacks.
        spacing: The spacing scale.
        radius: Border radius used on panels.
        verdict_colors: Verdict → colour mapping.
        family_colors: Family → colour mapping.
    """

    palette: dict[str, str] = field(default_factory=lambda: dict(PALETTE))
    fonts: dict[str, str] = field(default_factory=lambda: dict(FONT_STACK))
    spacing: dict[str, str] = field(default_factory=lambda: dict(SPACING))
    radius: str = "10px"
    verdict_colors: dict[str, str] = field(default_factory=lambda: dict(VERDICT_COLORS))
    family_colors: dict[str, str] = field(default_factory=lambda: dict(FAMILY_COLORS))

    def color(self, name: str) -> str:
        """Return a palette colour by name.

        Args:
            name: Palette key.

        Returns:
            Hex colour string. Falls back to ``text`` if unknown.
        """
        return self.palette.get(name, self.palette["text"])

    def verdict_color(self, verdict: str) -> str:
        """Return the colour used for a verdict label.

        Args:
            verdict: One of ``BENIGN``, ``SUSPICIOUS``, ``MALICIOUS``.

        Returns:
            Hex colour string.
        """
        return self.verdict_colors.get(verdict.upper(), self.palette["neutral"])

    def family_color(self, family: str) -> str:
        """Return the colour used for a family id.

        Args:
            family: Canonical family id.

        Returns:
            Hex colour string.
        """
        return self.family_colors.get(family, self.palette["neutral"])


BRAND: Final[Brand] = Brand()


# --------------------------------------------------------------------------- #
# Plotly template
# --------------------------------------------------------------------------- #
_TEMPLATE_NAME = "ceda"
_REGISTERED = {"done": False}


def register_plotly_template() -> str:
    """Register the professional Plotly template ``"ceda"``.

    The template uses the dashboard's panel color explicitly so charts
    remain readable in Streamlit's embedded Plotly frames.

    Returns:
        The registered template name.

    Side effects:
        Registers the template with :mod:`plotly.io`. Idempotent.
    """
    if _REGISTERED["done"]:
        return _TEMPLATE_NAME
    template = go.layout.Template()
    template.layout = go.Layout(
        paper_bgcolor=PALETTE["panel"],
        plot_bgcolor=PALETTE["panel"],
        font=dict(
            family=FONT_STACK["body"],
            size=12,
            color=PALETTE["text"],
        ),
        title=dict(
            font=dict(
                family=FONT_STACK["heading"],
                size=16,
                color=PALETTE["text"],
            ),
            x=0.02,
            xanchor="left",
        ),
        colorway=list(_CATEGORICAL_CYCLE),
        xaxis=dict(
            gridcolor=PALETTE["grid"],
            zerolinecolor=PALETTE["grid"],
            linecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_muted"], size=11),
            title=dict(font=dict(color=PALETTE["text_muted"], size=12)),
        ),
        yaxis=dict(
            gridcolor=PALETTE["grid"],
            zerolinecolor=PALETTE["grid"],
            linecolor=PALETTE["border"],
            tickfont=dict(color=PALETTE["text_muted"], size=11),
            title=dict(font=dict(color=PALETTE["text_muted"], size=12)),
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor=PALETTE["border"],
            borderwidth=0,
            font=dict(color=PALETTE["text"], size=11),
        ),
        hoverlabel=dict(
            bgcolor=PALETTE["panel_alt"],
            bordercolor=PALETTE["border"],
            font=dict(color=PALETTE["text"], family=FONT_STACK["mono"], size=11),
        ),
        margin=dict(l=48, r=24, t=56, b=48),
    )
    pio.templates[_TEMPLATE_NAME] = template
    pio.templates.default = _TEMPLATE_NAME
    _REGISTERED["done"] = True
    return _TEMPLATE_NAME


def plotly_palette() -> tuple[str, ...]:
    """Return the ordered categorical colour cycle for Plotly traces.

    Returns:
        A tuple of hex colours.
    """
    return _CATEGORICAL_CYCLE


def family_sequence(families: list[str]) -> list[str]:
    """Return the colours corresponding to ``families``.

    Args:
        families: Ordered list of family ids.

    Returns:
        Ordered list of hex colours (one per family), using the family
        colour map when a match exists, otherwise cycling through the
        categorical palette.
    """
    out: list[str] = []
    for i, family in enumerate(families):
        if family in FAMILY_COLORS:
            out.append(FAMILY_COLORS[family])
        else:
            out.append(_CATEGORICAL_CYCLE[i % len(_CATEGORICAL_CYCLE)])
    return out


# --------------------------------------------------------------------------- #
# Global CSS
# --------------------------------------------------------------------------- #
def get_global_css() -> str:
    """Return the CSS injected into the Streamlit app on every page.

    The CSS implements:

    * the Google Fonts import,
    * typography overrides for Streamlit's default widgets,
    * a clean, low-contrast application background,
    * hidden Streamlit chrome (main menu, footer, "Made with Streamlit"),
    * a left sidebar rail with a subtle divider,
    * a card style with thin borders and 6 px radius,
    * ``prefers-reduced-motion`` handling for any transition.

    Returns:
        The full CSS document as a single string.
    """
    pal = PALETTE
    fnt = FONT_STACK
    return f"""
{GOOGLE_FONTS_IMPORT}

:root {{
  --ceda-bg: {pal["bg"]};
  --ceda-panel: {pal["panel"]};
  --ceda-panel-alt: {pal["panel_alt"]};
  --ceda-grid: {pal["grid"]};
  --ceda-border: {pal["border"]};
  --ceda-text: {pal["text"]};
  --ceda-muted: {pal["text_muted"]};
  --ceda-subtle: {pal["text_subtle"]};
  --ceda-primary: {pal["primary"]};
  --ceda-positive: {pal["positive"]};
  --ceda-warning: {pal["warning"]};
  --ceda-danger: {pal["danger"]};
  --ceda-info: {pal["info"]};
  --ceda-radius: 10px;
}}

html, body, [class*="css"] {{
  font-family: {fnt["body"]};
  color: var(--ceda-text);
  background-color: var(--ceda-bg);
}}

h1, h2, h3, h4, h5 {{
  font-family: {fnt["heading"]};
  letter-spacing: 0.01em;
  color: var(--ceda-text);
}}

/* Neutral page surface. */
.stApp {{
  background-color: var(--ceda-bg);
}}

main .block-container {{
  max-width: 1480px;
  padding-top: 2rem;
  padding-bottom: 4rem;
}}

/* Hide Streamlit chrome. */
#MainMenu, header [data-testid="stToolbar"], footer, .stDeployButton {{
  visibility: hidden !important;
  height: 0 !important;
}}
div[data-testid="stSidebarNav"] {{
  display: none !important;
}}

/* Sidebar rail. */
section[data-testid="stSidebar"] {{
  background-color: var(--ceda-panel);
  border-right: 1px solid var(--ceda-border);
}}
section[data-testid="stSidebar"] * {{
  color: var(--ceda-text) !important;
}}
section[data-testid="stSidebar"] hr {{
  border-color: var(--ceda-border);
}}
section[data-testid="stSidebar"] .ceda-nav-group {{
  margin: 12px 0 5px 0;
  color: var(--ceda-subtle);
  font-size: 10px;
  font-weight: 700;
  letter-spacing: 0.1em;
}}
section[data-testid="stSidebar"] .stButton > button {{
  min-height: 2.5rem;
  text-align: left;
  border-radius: 8px;
}}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
  background: #EAF1FA;
  border-color: #C4D5EA;
  color: var(--ceda-primary) !important;
}}

.ceda-page-header {{
  padding: 0 0 18px 0;
  margin: 0 0 24px 0;
  border-bottom: 1px solid var(--ceda-border);
}}
.ceda-page-eyebrow {{
  margin: 0 0 5px 0;
  color: var(--ceda-primary);
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}}
.ceda-page-title {{
  margin: 0;
  color: var(--ceda-text);
  font-family: {fnt["heading"]};
  font-size: clamp(26px, 3vw, 34px);
  font-weight: 700;
  line-height: 1.15;
}}
.ceda-page-subtitle {{
  max-width: 76ch;
  margin: 9px 0 0 0;
  color: var(--ceda-muted);
  font-size: 14px;
  line-height: 1.55;
}}

/* Cards. */
.ceda-card {{
  background-color: var(--ceda-panel);
  border: 1px solid var(--ceda-border);
  border-radius: var(--ceda-radius);
  padding: 16px 20px;
  margin-bottom: 16px;
  box-shadow: 0 2px 8px rgba(20, 42, 64, 0.04);
}}
.ceda-card h3 {{
  margin: 0 0 8px 0;
  font-size: 14px;
  font-weight: 600;
  color: var(--ceda-muted);
  text-transform: uppercase;
  letter-spacing: 0.06em;
}}
.ceda-card p {{
  margin: 0;
  color: var(--ceda-text);
}}

/* KPI tiles. */
.ceda-kpi {{
  background-color: var(--ceda-panel);
  border: 1px solid var(--ceda-border);
  border-left: 3px solid var(--ceda-primary);
  border-radius: var(--ceda-radius);
  padding: 14px 18px;
  margin-bottom: 12px;
  box-shadow: 0 2px 8px rgba(20, 42, 64, 0.04);
}}
.ceda-kpi .label {{
  font-size: 11px;
  font-weight: 600;
  color: var(--ceda-muted);
  text-transform: uppercase;
  letter-spacing: 0.08em;
  margin-bottom: 4px;
}}
.ceda-kpi .value {{
  font-family: {fnt["mono"]};
  font-size: 22px;
  font-weight: 600;
  color: var(--ceda-text);
  line-height: 1.15;
}}
.ceda-kpi .delta {{
  font-family: {fnt["mono"]};
  font-size: 11px;
  color: var(--ceda-positive);
  margin-top: 4px;
}}

/* Terminal-style log panel. */
.ceda-log {{
  background-color: var(--ceda-panel-alt);
  border: 1px solid var(--ceda-border);
  border-radius: var(--ceda-radius);
  padding: 12px 14px;
  font-family: {fnt["mono"]};
  font-size: 12px;
  color: var(--ceda-text);
  max-height: 260px;
  overflow-y: auto;
}}
.ceda-log .ts {{ color: var(--ceda-muted); }}
.ceda-log .lvl-info {{ color: var(--ceda-info); }}
.ceda-log .lvl-warn {{ color: var(--ceda-warning); }}
.ceda-log .lvl-error {{ color: var(--ceda-danger); }}

/* Verdict chips. */
.ceda-chip {{
  display: inline-block;
  padding: 3px 10px;
  border-radius: 999px;
  font-family: {fnt["mono"]};
  font-size: 11px;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}}
.ceda-chip.benign     {{ background: rgba(63,185,124,0.12); color: var(--ceda-positive); border: 1px solid rgba(63,185,124,0.35); }}
.ceda-chip.suspicious {{ background: rgba(229,177,60,0.12); color: var(--ceda-warning);  border: 1px solid rgba(229,177,60,0.35); }}
.ceda-chip.malicious  {{ background: rgba(227,93,93,0.12);  color: var(--ceda-danger);   border: 1px solid rgba(227,93,93,0.35); }}

/* Tabs. */
[data-testid="stTabs"] button[role="tab"] {{
  font-family: {fnt["body"]};
  color: var(--ceda-muted);
  font-weight: 500;
}}
[data-testid="stTabs"] button[aria-selected="true"] {{
  color: var(--ceda-primary);
  border-bottom-color: var(--ceda-primary);
}}

/* Buttons. */
.stButton > button {{
  background-color: var(--ceda-panel);
  color: var(--ceda-text);
  border: 1px solid var(--ceda-border);
  border-radius: 8px;
  font-family: {fnt["body"]};
  font-weight: 500;
  transition: background-color 0.15s ease, border-color 0.15s ease;
}}
.stButton > button:hover {{
  background-color: #EFF5FC;
  border-color: #9EB9DA;
  color: var(--ceda-primary);
}}

/* Expanders. */
.streamlit-expanderHeader {{
  font-family: {fnt["body"]};
  font-weight: 500;
  color: var(--ceda-muted);
}}

/* Monospace for dataframe numeric columns. */
[data-testid="stDataFrame"] [role="gridcell"] {{
  font-family: {fnt["mono"]};
  font-size: 12px;
}}

/* Reduced motion. */
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }}
}}
"""


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def inject_into_streamlit() -> None:
    """Inject the design system CSS into the current Streamlit app.

    Imports Streamlit lazily so importing this module in a non-Streamlit
    context (e.g. tests, PDF generator) does not pull Streamlit into
    memory.

    Side effects:
        Adds the global stylesheet to the current page.
    """
    import streamlit as st

    st.markdown(f"<style>{get_global_css()}</style>", unsafe_allow_html=True)


__all__ = [
    "PALETTE",
    "FONT_STACK",
    "SPACING",
    "VERDICT_COLORS",
    "FAMILY_COLORS",
    "GOOGLE_FONTS_IMPORT",
    "Brand",
    "BRAND",
    "register_plotly_template",
    "plotly_palette",
    "family_sequence",
    "get_global_css",
    "inject_into_streamlit",
]