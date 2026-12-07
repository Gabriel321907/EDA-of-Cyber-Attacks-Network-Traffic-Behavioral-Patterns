# FILE: dashboard/components/filters.py
"""Cross-page filter state for the CybersecurityEDA dashboard.

The dashboard has three shared filter widgets — **family**, **file** and
**time window** — used on multiple pages (Overview, Ingest & Quality,
Univariate/Bivariate, Signatures, Prediction Console, Live Monitor). This
module provides:

* :class:`FilterState` — an immutable snapshot of the current selection,
  stored in ``st.session_state`` under a well-known key so every page
  reads and writes the *same* state.
* :func:`sidebar_filters` — render the filter widgets in the sidebar and
  return the updated :class:`FilterState`.
* :func:`apply_filters` — filter a DataFrame according to the state.
* :func:`filter_state` / :func:`set_filter_state` — explicit accessors
  used by tests and by the pages that need to update the state without
  re-rendering the sidebar.

Defaults are sensible: "all" families, "all" files, "all time".

Synopsis objective served: user requirement "cross-page filter state";
supports §4.13 pages 01, 02, 03, 06, 08, 09.

Side effects: writes ``st.session_state["ceda.filters"]``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping, Optional, Sequence

import pandas as pd


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
STATE_KEY: str = "ceda.filters"
_ALL = "All"


@dataclass(frozen=True)
class FilterState:
    """An immutable snapshot of the current dashboard filters.

    Attributes:
        families: Selected family ids. Empty tuple = all families.
        files: Selected source filenames. Empty tuple = all files.
        time_window: One of ``"all"``, ``"1h"``, ``"6h"``, ``"24h"``,
            ``"7d"``, ``"custom"``.
        custom_start: ISO-8601 start time (only used when
            ``time_window == "custom"``).
        custom_end: ISO-8601 end time.
    """

    families: tuple[str, ...] = field(default_factory=tuple)
    files: tuple[str, ...] = field(default_factory=tuple)
    time_window: str = "all"
    custom_start: str = ""
    custom_end: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of the filter fields.
        """
        return {
            "families": list(self.families),
            "files": list(self.files),
            "time_window": self.time_window,
            "custom_start": self.custom_start,
            "custom_end": self.custom_end,
        }

    def is_empty(self) -> bool:
        """Return ``True`` if no filter is active.

        Returns:
            Boolean flag.
        """
        return (
            not self.families
            and not self.files
            and self.time_window == "all"
        )

    def with_families(self, families: Iterable[str]) -> "FilterState":
        """Return a copy with ``families`` replaced.

        Args:
            families: New family selection.

        Returns:
            The new :class:`FilterState`.
        """
        return replace(self, families=tuple(sorted({f for f in families if f})))

    def with_files(self, files: Iterable[str]) -> "FilterState":
        """Return a copy with ``files`` replaced.

        Args:
            files: New file selection.

        Returns:
            The new :class:`FilterState`.
        """
        return replace(self, files=tuple(sorted({f for f in files if f})))

    def with_time_window(self, window: str,
                         custom_start: str = "",
                         custom_end: str = "") -> "FilterState":
        """Return a copy with the time window replaced.

        Args:
            window: New time window.
            custom_start: Start time (only used for ``"custom"``).
            custom_end: End time (only used for ``"custom"``).

        Returns:
            The new :class:`FilterState`.
        """
        return replace(
            self,
            time_window=str(window),
            custom_start=str(custom_start),
            custom_end=str(custom_end),
        )

    def summary(self) -> str:
        """Return a one-line human summary of the filters.

        Returns:
            A short string such as ``"3 families · 2 files · last 1h"``.
        """
        parts: list[str] = []
        parts.append(
            f"{len(self.families)} families" if self.families else "all families"
        )
        parts.append(f"{len(self.files)} files" if self.files else "all files")
        if self.time_window == "all":
            parts.append("all time")
        elif self.time_window == "custom":
            parts.append(f"{self.custom_start or '?'} → {self.custom_end or '?'}")
        else:
            parts.append(f"last {self.time_window}")
        return " · ".join(parts)


# --------------------------------------------------------------------------- #
# Session helpers
# --------------------------------------------------------------------------- #
def filter_state() -> FilterState:
    """Return the current filter state, initialising it if needed.

    Returns:
        The current :class:`FilterState`. Callers must be inside a
        Streamlit context (this function uses ``st.session_state``).
    """
    import streamlit as st

    state = st.session_state.get(STATE_KEY)
    if isinstance(state, FilterState):
        return state
    fresh = FilterState()
    st.session_state[STATE_KEY] = fresh
    return fresh


def set_filter_state(state: FilterState) -> None:
    """Replace the current filter state.

    Args:
        state: The new :class:`FilterState`.

    Side effects:
        Writes ``st.session_state[STATE_KEY]``.
    """
    import streamlit as st

    if not isinstance(state, FilterState):
        raise TypeError("state must be a FilterState")
    st.session_state[STATE_KEY] = state


def reset_filter_state() -> None:
    """Clear every filter back to the defaults.

    Side effects:
        Writes ``st.session_state[STATE_KEY]`` with a fresh instance.
    """
    import streamlit as st

    st.session_state[STATE_KEY] = FilterState()


# --------------------------------------------------------------------------- #
# Sidebar widget
# --------------------------------------------------------------------------- #
_TIME_WINDOWS: Sequence[tuple[str, str]] = (
    ("all", "All time"),
    ("1h", "Last hour"),
    ("6h", "Last 6 hours"),
    ("24h", "Last 24 hours"),
    ("7d", "Last 7 days"),
    ("custom", "Custom…"),
)


def sidebar_filters(available_families: Iterable[str] | None = None,
                    available_files: Iterable[str] | None = None,
                    title: str = "Filters") -> FilterState:
    """Render the sidebar filters and return the updated state.

    Args:
        available_families: Families offered in the multi-select. If
            ``None``, the canonical list is used.
        available_files: Files offered in the multi-select. If ``None``,
            the list from the manifest is used (best-effort).
        title: Section title shown above the widgets.

    Returns:
        The updated :class:`FilterState`.

    Side effects:
        Writes into the current Streamlit app and
        ``st.session_state[STATE_KEY]``.
    """
    import streamlit as st

    state = filter_state()
    families = list(available_families) if available_families is not None else _default_families()
    files = list(available_files) if available_files is not None else _default_files()

    st.sidebar.markdown(
        f"<div style='font-size:11px;font-weight:600;letter-spacing:0.08em;"
        f"text-transform:uppercase;color:#8FA3B4;margin:8px 0 4px 0;'>"
        f"{title}</div>",
        unsafe_allow_html=True,
    )
    with st.sidebar.expander("Configure", expanded=False):
        family_selection = st.multiselect(
            "Families",
            options=families,
            default=[f for f in families if f in state.families],
            key=f"{STATE_KEY}.families",
        )
        file_selection = st.multiselect(
            "Files",
            options=files,
            default=[f for f in files if f in state.files],
            key=f"{STATE_KEY}.files",
        )
        window_values = [w for w, _ in _TIME_WINDOWS]
        window_labels = [lbl for _, lbl in _TIME_WINDOWS]
        current_idx = window_values.index(state.time_window) if state.time_window in window_values else 0
        window_label = st.radio(
            "Time window",
            options=window_labels,
            index=current_idx,
            key=f"{STATE_KEY}.window",
            horizontal=False,
        )
        window = window_values[window_labels.index(window_label)]
        custom_start = state.custom_start
        custom_end = state.custom_end
        if window == "custom":
            start = st.text_input(
                "Start (ISO-8601)",
                value=custom_start,
                key=f"{STATE_KEY}.custom_start",
            )
            end = st.text_input(
                "End (ISO-8601)",
                value=custom_end,
                key=f"{STATE_KEY}.custom_end",
            )
            custom_start, custom_end = start, end

    updated = (
        state
        .with_families(family_selection)
        .with_files(file_selection)
        .with_time_window(window, custom_start, custom_end)
    )
    st.session_state[STATE_KEY] = updated

    st.sidebar.markdown(
        f"<div style='font-size:11px;color:#8FA3B4;margin-top:6px;'>"
        f"{updated.summary()}</div>",
        unsafe_allow_html=True,
    )
    if st.sidebar.button("Reset filters", key=f"{STATE_KEY}.reset"):
        reset_filter_state()
        st.rerun()
    return updated


# --------------------------------------------------------------------------- #
# Apply
# --------------------------------------------------------------------------- #
def apply_filters(df: pd.DataFrame,
                  state: FilterState | None = None,
                  family_column: str = "family",
                  file_column: str = "src_file",
                  timestamp_column: str = "timestamp") -> pd.DataFrame:
    """Return a filtered copy of ``df``.

    Args:
        df: Input DataFrame.
        state: Optional filter state. Defaults to :func:`filter_state`.
        family_column: Name of the family column.
        file_column: Name of the file column (ignored if absent).
        timestamp_column: Name of the timestamp column (ignored if
            absent).

    Returns:
        The filtered DataFrame. Missing columns cause that filter to be
        skipped (with no error) so the function is safe on any frame.
    """
    if state is None:
        try:
            state = filter_state()
        except Exception:  # noqa: BLE001 — outside a Streamlit context
            return df
    working = df
    if state.families and family_column in working.columns:
        working = working[working[family_column].astype(str).isin(state.families)]
    if state.files and file_column in working.columns:
        working = working[working[file_column].astype(str).isin(state.files)]
    if state.time_window != "all" and timestamp_column in working.columns:
        try:
            ts = pd.to_datetime(working[timestamp_column], errors="coerce")
            if state.time_window == "custom":
                start = pd.to_datetime(state.custom_start, errors="coerce") if state.custom_start else None
                end = pd.to_datetime(state.custom_end, errors="coerce") if state.custom_end else None
                if start is not None and not pd.isna(start):
                    working = working[ts >= start]
                    ts = ts.loc[working.index]
                if end is not None and not pd.isna(end):
                    working = working[ts <= end]
            else:
                latest = ts.max()
                if pd.isna(latest):
                    return working
                deltas = {
                    "1h": pd.Timedelta(hours=1),
                    "6h": pd.Timedelta(hours=6),
                    "24h": pd.Timedelta(hours=24),
                    "7d": pd.Timedelta(days=7),
                }
                delta = deltas.get(state.time_window)
                if delta is not None:
                    working = working[ts >= (latest - delta)]
        except Exception:  # noqa: BLE001
            return working
    return working


# --------------------------------------------------------------------------- #
# Defaults from disk
# --------------------------------------------------------------------------- #
def _default_families() -> list[str]:
    """Return the canonical family list.

    Returns:
        Sorted family ids.
    """
    try:
        from src.explain.mitre import available_families

        families = ["benign"] + available_families()
        return sorted(set(families))
    except Exception:  # noqa: BLE001
        return [
            "benign", "botnet", "brute_force", "ddos",
            "dos", "heartbleed", "infiltration", "web",
        ]


def _default_files() -> list[str]:
    """Return the list of raw filenames from the manifest (if any).

    Returns:
        Sorted filenames.
    """
    try:
        from src.ingest.manifest import load_manifest

        manifest = load_manifest()
        names = [
            str(entry.get("basename", ""))
            for entry in manifest.get("files", []) or []
            if isinstance(entry, dict) and entry.get("basename")
        ]
        return sorted(names)
    except Exception:  # noqa: BLE001
        return []


__all__ = [
    "STATE_KEY",
    "FilterState",
    "filter_state",
    "set_filter_state",
    "reset_filter_state",
    "sidebar_filters",
    "apply_filters",
]