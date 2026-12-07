# FILE: src/registry/versioning.py
"""Semver helpers for the model registry.

Provides a small, deterministic set of utilities for version-string
manipulation used by :mod:`src.registry.model_store` and by pipelines that
publish new artifacts:

* :func:`parse_semver` — parse and validate a semantic version string.
* :func:`bump` — increment major/minor/patch.
* :func:`next_version` — pick the next version for a model in the store
  according to a policy string (``"patch"``, ``"minor"``, ``"major"``, or
  a literal semver string).
* :func:`is_newer` — compare two semver strings.
* :func:`latest_version` — return the latest of a list of semvers.

All functions are pure; no filesystem access happens here except in
:func:`next_version`, which is given a store and model name.

Synopsis objective served: §4.11 registry (versioning).

Side effects: none (except the read-only store queries in
:func:`next_version`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from src.registry.model_store import ModelStore
from src.utils.validate import RegistryError


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Semver:
    """A parsed semantic version.

    Attributes:
        major: Major component.
        minor: Minor component.
        patch: Patch component.
    """

    major: int
    minor: int
    patch: int

    def __str__(self) -> str:
        """Render as ``"MAJOR.MINOR.PATCH"``.

        Returns:
            The semver string.
        """
        return f"{self.major}.{self.minor}.{self.patch}"

    def bump(self, part: str) -> "Semver":
        """Return a new :class:`Semver` with ``part`` incremented.

        Args:
            part: One of ``"major"``, ``"minor"``, ``"patch"``.

        Returns:
            The incremented version.

        Raises:
            RegistryError: If ``part`` is unknown.
        """
        if part == "major":
            return Semver(self.major + 1, 0, 0)
        if part == "minor":
            return Semver(self.major, self.minor + 1, 0)
        if part == "patch":
            return Semver(self.major, self.minor, self.patch + 1)
        raise RegistryError(f"unknown bump part: {part!r}")

    def as_tuple(self) -> tuple[int, int, int]:
        """Return the tuple form ``(major, minor, patch)``.

        Returns:
            Tuple of integers.
        """
        return (self.major, self.minor, self.patch)


# --------------------------------------------------------------------------- #
# Parsing / formatting
# --------------------------------------------------------------------------- #
def parse_semver(value: str) -> Semver:
    """Parse ``"MAJOR.MINOR.PATCH"`` into a :class:`Semver`.

    Args:
        value: The version string.

    Returns:
        The parsed :class:`Semver`.

    Raises:
        RegistryError: If ``value`` is not a plain semver string.
    """
    if not isinstance(value, str) or not value:
        raise RegistryError(f"invalid semver: {value!r}")
    parts = value.strip().split(".")
    if len(parts) != 3:
        raise RegistryError(f"invalid semver (expected 3 parts): {value!r}")
    try:
        major, minor, patch = (int(p) for p in parts)
    except ValueError as exc:
        raise RegistryError(f"invalid semver components: {value!r}") from exc
    if major < 0 or minor < 0 or patch < 0:
        raise RegistryError(f"semver components must be non-negative: {value!r}")
    return Semver(major, minor, patch)


def format_semver(version: Semver) -> str:
    """Return ``"MAJOR.MINOR.PATCH"`` for a :class:`Semver`.

    Args:
        version: The version.

    Returns:
        The string form.
    """
    return str(version)


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #
def is_newer(candidate: str, reference: str) -> bool:
    """Return ``True`` if ``candidate`` > ``reference``.

    Args:
        candidate: Candidate semver.
        reference: Reference semver.

    Returns:
        Boolean flag.

    Raises:
        RegistryError: If either string is invalid.
    """
    return parse_semver(candidate).as_tuple() > parse_semver(reference).as_tuple()


def latest_version(versions: Iterable[str]) -> str | None:
    """Return the highest semver in ``versions``.

    Args:
        versions: Iterable of semver strings.

    Returns:
        The highest semver string, or ``None`` if ``versions`` is empty.
        Invalid versions are silently skipped.
    """
    parsed: list[tuple[tuple[int, int, int], str]] = []
    for v in versions:
        try:
            parsed.append((parse_semver(v).as_tuple(), v))
        except RegistryError:
            continue
    if not parsed:
        return None
    parsed.sort()
    return parsed[-1][1]


# --------------------------------------------------------------------------- #
# Bump / next-version helpers
# --------------------------------------------------------------------------- #
def bump(version: str, part: str = "patch") -> str:
    """Return ``version`` with ``part`` incremented.

    Args:
        version: A valid semver string.
        part: One of ``"major"``, ``"minor"``, ``"patch"``.

    Returns:
        The incremented semver string.

    Raises:
        RegistryError: If ``version`` is invalid or ``part`` is unknown.
    """
    return str(parse_semver(version).bump(part))


def next_version(store: ModelStore,
                 family: str,
                 name: str,
                 policy: str = "patch") -> str:
    """Compute the next version for a model according to ``policy``.

    Args:
        store: The :class:`ModelStore` instance.
        family: Model family.
        name: Model name.
        policy: Either a bump part (``"patch"``, ``"minor"``, ``"major"``)
            or a literal semver string to use verbatim.

    Returns:
        The next version string.

    Raises:
        RegistryError: If ``policy`` is invalid or the literal version
            already exists.

    Side effects:
        Reads the version list from the store (no writes).
    """
    existing = store.list_versions(family, name)
    if policy in ("patch", "minor", "major"):
        if not existing:
            return "0.1.0"
        latest = latest_version(existing)
        if latest is None:
            raise RegistryError(
                f"could not determine latest version for {family}/{name}"
            )
        return bump(latest, policy)
    # Treat as literal.
    try:
        parse_semver(policy)
    except RegistryError as exc:
        raise RegistryError(
            f"invalid version policy {policy!r}: use patch/minor/major or a semver string"
        ) from exc
    if policy in existing:
        raise RegistryError(
            f"version {policy} already exists for {family}/{name}"
        )
    return policy


def sort_versions(versions: Sequence[str], reverse: bool = False) -> list[str]:
    """Return ``versions`` sorted by semver.

    Args:
        versions: Iterable of semver strings.
        reverse: If ``True``, newest first.

    Returns:
        Sorted list. Invalid versions are dropped.
    """
    parsed: list[tuple[tuple[int, int, int], str]] = []
    for v in versions:
        try:
            parsed.append((parse_semver(v).as_tuple(), v))
        except RegistryError:
            continue
    parsed.sort(reverse=reverse)
    return [v for _, v in parsed]