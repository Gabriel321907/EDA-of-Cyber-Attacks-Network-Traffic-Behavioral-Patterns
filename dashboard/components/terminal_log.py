# FILE: dashboard/components/terminal_log.py
"""Terminal-style log panel for the dashboard.

Renders a small scrolling log surface that mimics a terminal (monospace
green-on-black) but in the *professional* palette from
:mod:`dashboard.theme.cyberpunk`. Designed for the Live Monitor page
(09) so operators can watch what the dashboard is doing without
opening the browser console.

The panel is purely presentational: callers pass in a list of
:class:`LogEntry` objects and the panel renders them. It does not read
log files itself so that tests can assert on rendered HTML without
filesystem access.

Synopsis objective served: §4.13 dashboard — terminal log panel.

Side effects: none unless :meth:`LogPanel.render` is called (writes to
Streamlit).
"""

from __future__ import annotations

import datetime as _dt
import html
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from dashboard.theme.cyberpunk import BRAND


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LogEntry:
    """One line in the terminal log.

    Attributes:
        timestamp: ISO-8601 timestamp string.
        level: ``"INFO"``, ``"WARN"``, ``"ERROR"``, ``"DEBUG"`` or
            ``"TRACE"``.
        message: Log message text.
        source: Optional source (component or subsystem).
    """

    timestamp: str
    level: str
    message: str
    source: str = ""

    @classmethod
    def now(cls, level: str, message: str, source: str = "") -> "LogEntry":
        """Build a :class:`LogEntry` with the current UTC timestamp.

        Args:
            level: Log level string.
            message: Log message.
            source: Optional source tag.

        Returns:
            A populated :class:`LogEntry`.
        """
        return cls(
            timestamp=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            level=str(level).upper(),
            message=message,
            source=source,
        )


# --------------------------------------------------------------------------- #
# Panel
# --------------------------------------------------------------------------- #
@dataclass
class LogPanel:
    """A scrolling log panel with a fixed maximum number of entries.

    Attributes:
        max_entries: Maximum number of entries kept in memory. When the
            caller appends past this limit, the oldest entries are
            dropped first.
        entries: The retained log entries.
    """

    max_entries: int = 200
    entries: list[LogEntry] = field(default_factory=list)

    def append(self, entry: LogEntry) -> None:
        """Append one entry, trimming to ``max_entries``.

        Args:
            entry: The entry to add.
        """
        self.entries.append(entry)
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]

    def extend(self, entries: Iterable[LogEntry]) -> None:
        """Append multiple entries in order.

        Args:
            entries: Iterable of entries.
        """
        for entry in entries:
            self.append(entry)

    def clear(self) -> None:
        """Remove every entry.

        Side effects:
            Empties :attr:`entries`.
        """
        self.entries.clear()

    def filtered(self, min_level: str = "INFO") -> list[LogEntry]:
        """Return entries at or above ``min_level``.

        Args:
            min_level: Minimum level to keep (``"DEBUG"``, ``"INFO"``,
                ``"WARN"``, ``"ERROR"``).

        Returns:
            Filtered list of entries.
        """
        order = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40, "TRACE": 5}
        threshold = order.get(str(min_level).upper(), 20)
        return [e for e in self.entries if order.get(e.level, 20) >= threshold]

    def to_html(self, min_level: str = "INFO") -> str:
        """Return the log panel as an HTML string.

        Args:
            min_level: Minimum level to render.

        Returns:
            A self-contained HTML fragment. Safe to pass to
            ``st.markdown`` with ``unsafe_allow_html=True``.
        """
        colours = {
            "TRACE": BRAND.color("text_subtle"),
            "DEBUG": BRAND.color("text_subtle"),
            "INFO": BRAND.color("info"),
            "WARN": BRAND.color("warning"),
            "ERROR": BRAND.color("danger"),
        }
        lines: list[str] = ["<div class='ceda-log'>"]
        for entry in self.filtered(min_level):
            colour = colours.get(entry.level, BRAND.color("text_muted"))
            ts = html.escape(entry.timestamp)
            level = html.escape(entry.level.ljust(5))
            source = (
                f" <span style='color:{BRAND.color('text_muted')};'>"
                f"[{html.escape(entry.source)}]</span>"
                if entry.source
                else ""
            )
            msg = html.escape(entry.message)
            lines.append(
                f"<div><span class='ts'>{ts}</span> "
                f"<span style='color:{colour};'>{level}</span>"
                f"{source} <span>{msg}</span></div>"
            )
        if len(self.filtered(min_level)) == 0:
            lines.append(
                f"<div style='color:{BRAND.color('text_subtle')};'>"
                f"<em>No events yet.</em></div>"
            )
        lines.append("</div>")
        return "".join(lines)

    def render(self, title: str = "Event log",
               min_level: str = "INFO",
               show_counts: bool = True) -> None:
        """Render the panel into the current Streamlit app.

        Args:
            title: Panel title.
            min_level: Minimum level to show.
            show_counts: If ``True``, show per-level counts above the log.

        Side effects:
            Writes into the current Streamlit app.
        """
        import streamlit as st

        st.markdown(
            f"<h3 style='margin:0 0 6px 0;font-size:14px;font-weight:600;"
            f"color:{BRAND.color('text_muted')};text-transform:uppercase;"
            f"letter-spacing:0.06em;'>{html.escape(title)}</h3>",
            unsafe_allow_html=True,
        )
        if show_counts and self.entries:
            counts = {lvl: 0 for lvl in ("DEBUG", "INFO", "WARN", "ERROR")}
            for entry in self.entries:
                if entry.level in counts:
                    counts[entry.level] += 1
            parts = [
                f"<span style='color:{BRAND.color('text_muted')};font-size:11px;"
                f"margin-right:12px;'>"
                f"{lvl}: <strong style='color:{BRAND.color('text')};'>{n}</strong>"
                f"</span>"
                for lvl, n in counts.items()
            ]
            st.markdown("".join(parts), unsafe_allow_html=True)
        st.markdown(self.to_html(min_level=min_level), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def build_panel(entries: Sequence[LogEntry],
                max_entries: int = 200) -> LogPanel:
    """Build a :class:`LogPanel` from a sequence of entries.

    Args:
        entries: Initial entries.
        max_entries: Retention cap.

    Returns:
        A populated :class:`LogPanel`.
    """
    panel = LogPanel(max_entries=int(max_entries))
    panel.extend(entries)
    return panel


__all__ = [
    "LogEntry",
    "LogPanel",
    "build_panel",
]