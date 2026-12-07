# FILE: dashboard/components/explainers.py
"""Chart-explanation registry for the CybersecurityEDA dashboard.

Every chart in the dashboard carries an "About this chart" explanation.
This module is the single source of truth for those explanations, so the
same text is reused across:

* the dashboard pages (via :func:`render_explainer_expander`),
* the PDF report (via :mod:`src.eval.pdf_report`),
* the tests (via :func:`get_explainer` / :func:`EXPLAINERS`).

Key convention (aligned with :mod:`src.eda.*` modules):

* ``"univariate.histogram.<feature>"``
* ``"univariate.kde.<feature>"``
* ``"univariate.boxplot.top_variance"``
* ``"bivariate.scatter.<x>.<y>"``
* ``"bivariate.violin.<feature>"``
* ``"bivariate.splom"``
* ``"multivariate.correlation_heatmap"``
* ``"multivariate.dendrogram"``
* ``"signatures.family_radar"``
* ``"signatures.family_profile_heatmap"``
* ``"sankey.source_family_verdict"``
* ``"temporal.hour_of_day_heatmap"``
* ``"temporal.family_timeline"``
* ``"temporal.family_hourly_stacked"``

Prefix lookups: :func:`get_explainer` first tries an exact match, then
the longest registered prefix of the requested key. This lets features
carry a specific explanation (e.g. ``"univariate.histogram.flow_duration"``)
while falling back to a family-level default.

Synopsis objective served: user requirement "there should be explanation
of all graph … some buttons to explore about the chart".

Side effects: none. Rendering functions call into Streamlit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Optional


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ChartExplainer:
    """Structured description of a single chart.

    Attributes:
        title: Short human title.
        what: What the chart shows (one sentence).
        why: Why it matters for this project (one sentence).
        how: How to read it (one sentence, focused on interpretation).
        objective: The synopsis objective the chart satisfies.
        notes: Optional caveats or edge-case notes.
    """

    title: str
    what: str
    why: str
    how: str
    objective: str = ""
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
# A compact set of *templated* explainers. Feature-specific entries override
# the family-level default via the prefix lookup in ``get_explainer``.
EXPLAINERS: dict[str, ChartExplainer] = {
    # ---- univariate ------------------------------------------------------ #
    "univariate.histogram": ChartExplainer(
        title="Feature distribution per family",
        what=(
            "Overlaid histograms of a single numeric feature, one coloured trace "
            "per attack family, with density on the Y axis."
        ),
        why=(
            "Shows which features separate benign from attack traffic. A "
            "feature whose per-family histograms overlap heavily is a weak "
            "detector; one whose families clearly separate is a good "
            "candidate for the classifier."
        ),
        how=(
            "Read the horizontal position of a family's peak. Families whose "
            "peaks sit far from the benign peak are easy to detect; families "
            "whose peaks overlap the benign peak require additional features "
            "or the sequence model."
        ),
        objective="§4.3 Univariate distribution per family",
    ),
    "univariate.histogram.flow_duration": ChartExplainer(
        title="Flow duration by family",
        what=(
            "Distribution of flow duration (microseconds) per family. Log-"
            "scaled because durations span six orders of magnitude."
        ),
        why=(
            "Slowloris and other slow attacks produce extremely long-lived "
            "flows; volumetric floods produce very short flows. The overlap "
            "with benign is what makes duration alone insufficient."
        ),
        how=(
            "Compare the median of each family against the benign median. "
            "Slowloris shows a long right tail; DoS-Hulk stays close to "
            "benign."
        ),
        objective="§4.3 Univariate distribution per family",
    ),
    "univariate.histogram.packets_per_second": ChartExplainer(
        title="Packets per second by family",
        what="Per-family distribution of packets per second.",
        why=(
            "DDoS and DoS floods are the most obvious outliers here; "
            "infiltration and botnet traffic blend in with benign."
        ),
        how=(
            "Look at the tail above the benign maximum. Anything to the right "
            "of it is a strong candidate for the rule-based layer."
        ),
        objective="§4.3 Univariate distribution per family",
    ),
    "univariate.kde": ChartExplainer(
        title="Kernel density of a feature per family",
        what=(
            "Smoothed version of the histogram above, produced with a "
            "Gaussian kernel whose bandwidth is fitted per family."
        ),
        why=(
            "Easier to compare families when each trace is a smooth curve "
            "rather than a noisy histogram. Highlights bimodality and skew "
            "that the histogram can hide."
        ),
        how=(
            "Look for families with more than one mode, or a peak that the "
            "histogram only hinted at."
        ),
        objective="§4.3 Univariate KDE per family",
    ),
    "univariate.skewness_by_family": ChartExplainer(
        title="Skewness by traffic family",
        what=(
            "Compares the skewness of a numeric feature across traffic "
            "families using all available validation rows."
        ),
        why=(
            "Skewness shows whether unusually small or large values create "
            "a longer tail, and whether that shape differs by family."
        ),
        how=(
            "Bars right of zero are right-skewed; bars left of zero are "
            "left-skewed. The dashboard uses ±0.5 as a practical guide."
        ),
        notes=(
            "Skewness is sensitive to extreme values. Read it alongside the "
            "histogram and the sample size."
        ),
    ),
    "univariate.boxplot.top_variance": ChartExplainer(
        title="Top-variance features (boxplot)",
        what=(
            "Boxplots of the 20 highest-variance numeric features, one panel "
            "per feature, one box per family."
        ),
        why=(
            "Variance is a proxy for information; features that vary are "
            "more likely to carry signal. The boxplot shows the interquartile "
            "range and the median, which is robust to the heavy tails present "
            "in flow data."
        ),
        how=(
            "A family whose box sits outside the others is separable on "
            "that feature. Families whose boxes overlap are indistinguishable "
            "on that feature alone."
        ),
        objective="§4.3 Univariate boxplots (top-20 variance)",
    ),

    # ---- bivariate ------------------------------------------------------- #
    "bivariate.scatter": ChartExplainer(
        title="Feature-pair scatter",
        what=(
            "2-D scatter of two features, coloured by family, subsampled to "
            "at most 20 000 points for readability."
        ),
        why=(
            "Reveals joint structure that univariate plots miss. Families "
            "that separate cleanly in 2-D are easy for the model; families "
            "that overlap require combinations of features or sequence "
            "information."
        ),
        how=(
            "Look for clusters that belong to a single family and are far "
            "from the benign cloud. Overlapping clusters mean the two "
            "features alone cannot separate them."
        ),
        objective="§4.3 Bivariate scatter of top-MI feature pairs",
    ),
    "bivariate.violin": ChartExplainer(
        title="Feature distribution per family (violin)",
        what=(
            "Violin plot combining a boxplot with a rotated KDE; one violin "
            "per family."
        ),
        why=(
            "Violins show both the median and the full distribution shape, "
            "which is important for attack families whose distribution is "
            "bimodal."
        ),
        how=(
            "The white dot is the median; the thick bar is the IQR. Families "
            "whose violins are narrow and offset are strong detectors."
        ),
        objective="§4.3 Bivariate distribution per family",
    ),
    "bivariate.splom": ChartExplainer(
        title="Pairwise feature scatter matrix",
        what=(
            "A small scatter-matrix (SPLOM) on 3–4 top features, coloured "
            "by family, on a 3 000-point subsample."
        ),
        why=(
            "Gives a compact overview of how the strongest features combine. "
            "Reveals pairs that are correlated (diagonal bands) and families "
            "that occupy a distinct corner of the joint space."
        ),
        how=(
            "Look for clean family clusters along the diagonal panels; those "
            "are the ones the linear and tree models will get right."
        ),
        objective="§4.3 Bivariate scatter-matrix",
    ),

    # ---- multivariate ---------------------------------------------------- #
    "multivariate.correlation_heatmap": ChartExplainer(
        title="Spearman correlation heatmap",
        what=(
            "Spearman rank correlation between all selected numeric features, "
            "ordered by hierarchical clustering so that correlated blocks "
            "stand out."
        ),
        why=(
            "Highly correlated features add redundancy without information. "
            "The feature-selection stage prunes |ρ| > 0.95 to keep the model "
            "interpretable and stable."
        ),
        how=(
            "Red cells = positive correlation, blue cells = negative. Off-"
            "diagonal red blocks indicate redundant features; those are "
            "the ones the selection stage will drop."
        ),
        objective="§4.3 Multivariate clustered correlation heatmap",
    ),
    "multivariate.dendrogram": ChartExplainer(
        title="Feature cluster dendrogram",
        what=(
            "Hierarchical clustering tree of the features, using the same "
            "1 − |Spearman| distance as the heatmap."
        ),
        why=(
            "Shows which features cluster together in a correlation sense. "
            "Clusters that are widely separated are the natural groups for "
            "feature selection."
        ),
        how=(
            "Features that join at low distance are highly correlated. Cut "
            "the tree horizontally at 0.05 to see the natural clusters."
        ),
        objective="§4.3 Multivariate hierarchical clustering",
    ),

    # ---- signatures ------------------------------------------------------ #
    "signatures.family_radar": ChartExplainer(
        title="Per-family signature profile",
        what=(
            "Radar chart of z-scored median values of the curated signature "
            "features, one polygon per attack family."
        ),
        why=(
            "Gives a quick visual fingerprint for every family. A family "
            "with a distinct polygonal shape is easy to recognise in the "
            "dashboard and in the PDF report."
        ),
        how=(
            "Compare the shapes: families whose polygons point in the same "
            "direction are behaviourally similar and will be confused by "
            "any classifier."
        ),
        objective="§4.3 Per-family radar signature chart",
    ),
    "signatures.family_profile_heatmap": ChartExplainer(
        title="Family signature heatmap",
        what=(
            "Z-scored medians of the signature features, plotted as a "
            "family × feature heatmap."
        ),
        why=(
            "The same data as the radar, but easier to read for many "
            "families. Highlights which features are characteristically "
            "high or low for each family."
        ),
        how=(
            "Red cells = above the across-family average; blue = below. A "
            "row of mostly red is a family with an unusual profile on "
            "those features."
        ),
        objective="§4.3 Family signature heatmap",
    ),

    # ---- sankey ---------------------------------------------------------- #
    "sankey.source_family_verdict": ChartExplainer(
        title="Source → family → verdict Sankey",
        what=(
            "Flow diagram showing how traffic moves from source (dataset "
            "file or source IP) to predicted family to hybrid verdict."
        ),
        why=(
            "Shows the end-to-end behaviour of the hybrid engine in one "
            "picture. A healthy system sends most benign traffic to "
            "BENIGN and most attack traffic to SUSPICIOUS or MALICIOUS."
        ),
        how=(
            "Read left to right. Thick streams from an attack source into "
            "BENIGN mean the engine is missing detections; thick streams "
            "from benign sources into MALICIOUS mean it is over-flagging."
        ),
        objective="§4.3 Source→family→verdict Sankey",
    ),

    # ---- temporal -------------------------------------------------------- #
    "temporal.hour_of_day_heatmap": ChartExplainer(
        title="Family × hour-of-day volume",
        what=(
            "Heatmap of flow volume per family per hour of day, computed "
            "from the sampled raw CSVs that still carry timestamps."
        ),
        why=(
            "Reveals whether some families are active only at particular "
            "hours. Time-of-day patterns can be used by the live monitor "
            "to calibrate baselines."
        ),
        how=(
            "Bright cells indicate high volume. A row that is bright at "
            "3 a.m. and dark during business hours is characteristic of "
            "an automated attack."
        ),
        objective="§4.3 Hour-of-day traffic heatmap",
    ),
    "temporal.family_timeline": ChartExplainer(
        title="Per-family volume over time",
        what=(
            "Volume curve per family, resampled to 5-minute buckets."
        ),
        why=(
            "Shows the timeline of every attack campaign. Combined with "
            "the Time Machine replay, this is what lets analysts verify "
            "when a family first appeared."
        ),
        how=(
            "Look for spikes that line up across families: those are the "
            "moments a new dataset file takes over from the previous one."
        ),
        objective="§4.3 Temporal per-family volume",
    ),
    "temporal.family_hourly_stacked": ChartExplainer(
        title="Family counts per hour (stacked)",
        what=(
            "Stacked bar of family row counts per hour of day."
        ),
        why=(
            "Complements the heatmap with absolute counts, making it "
            "easier to see which family dominates a given hour."
        ),
        how=(
            "Read the total height to see overall traffic; read the "
            "coloured slices to see which family dominates."
        ),
        objective="§4.3 Temporal distribution per hour",
    ),
}


# --------------------------------------------------------------------------- #
# Lookup
# --------------------------------------------------------------------------- #
def get_explainer(key: str) -> ChartExplainer | None:
    """Return the explainer for ``key``, with prefix fallback.

    Args:
        key: Explainer key (exact or prefix).

    Returns:
        The best matching :class:`ChartExplainer`, or ``None`` if no
        candidate is found.
    """
    if not key:
        return None
    if key in EXPLAINERS:
        return EXPLAINERS[key]
    # Longest prefix match.
    candidates = [k for k in EXPLAINERS if key.startswith(k + ".")]
    if candidates:
        candidates.sort(key=len, reverse=True)
        return EXPLAINERS[candidates[0]]
    return None


def require_explainer(key: str) -> ChartExplainer:
    """Return the explainer for ``key`` or raise.

    Args:
        key: Explainer key.

    Returns:
        The :class:`ChartExplainer`.

    Raises:
        KeyError: If no matching explainer is found.
    """
    explainer = get_explainer(key)
    if explainer is None:
        raise KeyError(f"no explainer registered for key {key!r}")
    return explainer


def list_keys() -> list[str]:
    """Return all registered explainer keys, sorted.

    Returns:
        Sorted list of keys.
    """
    return sorted(EXPLAINERS.keys())


def validate_explainer_keys(keys: Iterable[str]) -> list[str]:
    """Return the subset of ``keys`` that have no registered explainer.

    Args:
        keys: Iterable of explainer keys (typically figure ids).

    Returns:
        List of missing keys (empty if all keys are registered).
    """
    return [k for k in keys if get_explainer(k) is None]


# --------------------------------------------------------------------------- #
# Streamlit rendering
# --------------------------------------------------------------------------- #
def render_explainer_expander(explainer: ChartExplainer,
                              expanded: bool = False,
                              container_height: Optional[int] = None) -> None:
    """Render the explainer inside a Streamlit expander.

    Args:
        explainer: The :class:`ChartExplainer` to render.
        expanded: Whether the expander starts open.
        container_height: Optional pixel height of the expander body.

    Side effects:
        Writes into the current Streamlit app.
    """
    import streamlit as st

    with st.expander(f"About this chart — {explainer.title}", expanded=expanded):
        if container_height:
            st.markdown(
                f"<div style='max-height:{container_height}px;overflow:auto;'>",
                unsafe_allow_html=True,
            )
        st.markdown(f"**What it shows.** {explainer.what}")
        st.markdown(f"**Why it matters.** {explainer.why}")
        st.markdown(f"**How to read it.** {explainer.how}")
        if explainer.objective:
            st.markdown(f"_Synopsis objective:_ {explainer.objective}")
        if explainer.notes:
            st.markdown(f"_Note:_ {explainer.notes}")
        if container_height:
            st.markdown("</div>", unsafe_allow_html=True)


def render_explainer_inline(explainer: ChartExplainer) -> None:
    """Render the explainer as inline captions (no expander).

    Args:
        explainer: The :class:`ChartExplainer` to render.

    Side effects:
        Writes into the current Streamlit app.
    """
    import streamlit as st

    st.markdown(f"**What it shows.** {explainer.what}")
    st.markdown(f"**Why it matters.** {explainer.why}")
    st.markdown(f"**How to read it.** {explainer.how}")
    if explainer.objective:
        st.caption(f"Synopsis objective: {explainer.objective}")


# --------------------------------------------------------------------------- #
# Mapping export for the PDF report
# --------------------------------------------------------------------------- #
def as_mapping() -> dict[str, dict[str, Any]]:
    """Return the registry as a ``key -> dict`` mapping.

    Used by :mod:`src.eval.pdf_report` to embed the same explanation text
    into the PDF.

    Returns:
        Dict of explainer keys to their ``as_dict`` payload.
    """
    return {key: explainer.as_dict() for key, explainer in EXPLAINERS.items()}


__all__ = [
    "ChartExplainer",
    "EXPLAINERS",
    "get_explainer",
    "require_explainer",
    "list_keys",
    "validate_explainer_keys",
    "render_explainer_expander",
    "render_explainer_inline",
    "as_mapping",
]