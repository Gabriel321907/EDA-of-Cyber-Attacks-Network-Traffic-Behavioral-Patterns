# FILE: src/features/registry.py
"""Feature-set registry for CybersecurityEDA.

Every frozen feature selection is stored as a versioned artifact under
``artifacts/features/versions/<semver>/selected.json`` with a metadata
sidecar. Downstream trainers and the API resolve the *active* version
through this module.

The registry mirrors the model registry's philosophy (see
:mod:`src.registry.model_store`):

* versions are immutable once written;
* activation is explicit (``activate(version)``);
* every version carries: dataset manifest sha, git commit, timestamp,
  number of features, MI score of the best feature, RFE ``k`` and
  Spearman threshold used.

Synopsis objective served: reproducibility (feature-set provenance) and
R2/R11 (typed, atomic file writes).

Side effects: writes/reads files under ``artifacts/features/``.
"""

from __future__ import annotations

import datetime as _dt
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config.paths import PATHS, rel
from src.utils.hash import hash_git_state, sha256_text
from src.utils.io import read_json, write_json
from src.utils.logger import get_logger
from src.utils.validate import FeatureError

_LOG = get_logger("features.registry")

VERSIONS_DIR: Path = PATHS.artifacts_features / "versions"
ACTIVE_POINTER: Path = PATHS.artifacts_features / "active.json"


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
@dataclass
class FeatureSetMeta:
    """Metadata record for a versioned feature set.

    Attributes:
        version: Semver string, e.g. ``"0.1.0"``.
        created_at: ISO-8601 UTC timestamp.
        n_features: Number of features in the set.
        features: Ordered feature names.
        source_manifest_sha: SHA-256 of ``data/samples/manifest.json`` at
            creation time (or empty string if unknown).
        git_commit: Git commit hash at creation time (or empty string).
        git_branch: Git branch name at creation time (or empty string).
        mi_top_k: Number of features the MI ranking considered.
        rfe_k: The RFE ``k`` the set was derived from.
        spearman_threshold: The Spearman cutoff applied.
        notes: Free-form notes.
    """

    version: str
    created_at: str
    n_features: int
    features: list[str] = field(default_factory=list)
    source_manifest_sha: str = ""
    git_commit: str = ""
    git_branch: str = ""
    mi_top_k: int = 0
    rfe_k: int = 0
    spearman_threshold: float = 0.95
    notes: str = ""

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields in primitive types.
        """
        return {
            "version": self.version,
            "created_at": self.created_at,
            "n_features": int(self.n_features),
            "features": list(self.features),
            "source_manifest_sha": self.source_manifest_sha,
            "git_commit": self.git_commit,
            "git_branch": self.git_branch,
            "mi_top_k": int(self.mi_top_k),
            "rfe_k": int(self.rfe_k),
            "spearman_threshold": float(self.spearman_threshold),
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _version_dir(version: str) -> Path:
    """Return the on-disk directory for a version.

    Args:
        version: Semver string.

    Returns:
        Path under :data:`VERSIONS_DIR`.

    Raises:
        FeatureError: If ``version`` contains path separators.
    """
    if "/" in version or "\\" in version or ".." in version:
        raise FeatureError(f"invalid version string: {version!r}")
    return VERSIONS_DIR / version


def _manifest_sha() -> str:
    """Return SHA-256 of the sample manifest if present.

    Returns:
        Hex digest or empty string.
    """
    manifest = PATHS.sample_manifest
    if not manifest.exists():
        return ""
    try:
        return sha256_text(manifest.read_text(encoding="utf-8"))
    except OSError:
        return ""


def bump_semver(current: str, part: str = "patch") -> str:
    """Increment a semver string.

    Args:
        current: Existing semver (``"MAJOR.MINOR.PATCH"``). Missing parts
            default to ``0``.
        part: One of ``"major"``, ``"minor"``, ``"patch"``.

    Returns:
        New semver string.

    Raises:
        FeatureError: If ``current`` cannot be parsed or ``part`` is not
            recognised.
    """
    try:
        major, minor, patch = (int(x) for x in current.split("."))
    except (ValueError, AttributeError) as exc:
        raise FeatureError(f"invalid semver: {current!r}") from exc
    if part == "major":
        major += 1
        minor = 0
        patch = 0
    elif part == "minor":
        minor += 1
        patch = 0
    elif part == "patch":
        patch += 1
    else:
        raise FeatureError(f"unknown semver part: {part!r}")
    return f"{major}.{minor}.{patch}"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #
def list_versions() -> list[str]:
    """Return all known feature-set versions, sorted semantically.

    Returns:
        List of semver strings.
    """
    if not VERSIONS_DIR.exists():
        return []
    versions = [
        p.name for p in VERSIONS_DIR.iterdir()
        if p.is_dir() and (p / "selected.json").exists()
    ]

    def _key(v: str) -> tuple[int, int, int]:
        try:
            return tuple(int(x) for x in v.split("."))  # type: ignore[return-value]
        except ValueError:
            return (0, 0, 0)

    return sorted(versions, key=_key)


def read_meta(version: str) -> FeatureSetMeta:
    """Read metadata for one version.

    Args:
        version: Semver string.

    Returns:
        Populated :class:`FeatureSetMeta`.

    Raises:
        FeatureError: If the version does not exist or is malformed.
    """
    version_dir = _version_dir(version)
    meta_path = version_dir / "meta.json"
    if not meta_path.exists():
        raise FeatureError(f"feature set {version} has no meta.json")
    payload = read_json(meta_path)
    if not isinstance(payload, dict):
        raise FeatureError(f"meta.json for {version} is not a mapping")
    return FeatureSetMeta(
        version=str(payload.get("version", version)),
        created_at=str(payload.get("created_at", "")),
        n_features=int(payload.get("n_features", 0)),
        features=list(payload.get("features", [])),
        source_manifest_sha=str(payload.get("source_manifest_sha", "")),
        git_commit=str(payload.get("git_commit", "")),
        git_branch=str(payload.get("git_branch", "")),
        mi_top_k=int(payload.get("mi_top_k", 0)),
        rfe_k=int(payload.get("rfe_k", 0)),
        spearman_threshold=float(payload.get("spearman_threshold", 0.95)),
        notes=str(payload.get("notes", "")),
    )


def publish(version: str,
            features: list[str],
            mi_top_k: int = 0,
            rfe_k: int = 0,
            spearman_threshold: float = 0.95,
            notes: str = "",
            overwrite: bool = False) -> FeatureSetMeta:
    """Publish a feature set as a new version.

    Args:
        version: Semver string for the new version.
        features: Ordered feature names.
        mi_top_k: Number of features the MI ranking considered.
        rfe_k: The RFE ``k`` used.
        spearman_threshold: Spearman cutoff applied.
        notes: Free-form notes.
        overwrite: If ``True``, replaces an existing version (only allowed
            for local experimentation; pipelines should never set this).

    Returns:
        The published :class:`FeatureSetMeta`.

    Raises:
        FeatureError: If the version already exists and ``overwrite`` is
            ``False``, or if ``features`` is empty.
    """
    if not features:
        raise FeatureError("cannot publish an empty feature set")
    version_dir = _version_dir(version)
    if version_dir.exists() and not overwrite:
        raise FeatureError(f"feature set {version} already exists")
    if version_dir.exists() and overwrite:
        shutil.rmtree(version_dir)
    version_dir.mkdir(parents=True, exist_ok=True)

    git = hash_git_state(PATHS.repo_root)
    meta = FeatureSetMeta(
        version=version,
        created_at=_dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        n_features=len(features),
        features=list(features),
        source_manifest_sha=_manifest_sha(),
        git_commit=str(git.get("commit", "")),
        git_branch=str(git.get("branch", "")),
        mi_top_k=int(mi_top_k),
        rfe_k=int(rfe_k),
        spearman_threshold=float(spearman_threshold),
        notes=notes,
    )
    write_json({"version": version, "selected": list(features)},
               version_dir / "selected.json", indent=2)
    write_json(meta.as_dict(), version_dir / "meta.json", indent=2)
    _LOG.info(
        "feature set published",
        extra={"version": version, "n_features": len(features)},
    )
    return meta


def activate(version: str) -> None:
    """Activate a feature-set version.

    Args:
        version: Semver string.

    Raises:
        FeatureError: If the version does not exist.

    Side effects:
        Writes ``artifacts/features/active.json`` pointing at ``version``.
    """
    if not _version_dir(version).exists():
        raise FeatureError(f"cannot activate missing version {version}")
    write_json(
        {
            "active": version,
            "activated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        },
        ACTIVE_POINTER,
        indent=2,
    )
    _LOG.info("feature set activated", extra={"version": version})


def active_version() -> str | None:
    """Return the active feature-set version.

    Returns:
        Semver string, or ``None`` if no active version is registered.
    """
    if not ACTIVE_POINTER.exists():
        return None
    try:
        payload = read_json(ACTIVE_POINTER)
    except Exception:  # noqa: BLE001
        return None
    if isinstance(payload, dict):
        value = payload.get("active")
        if isinstance(value, str) and _version_dir(value).exists():
            return value
    return None


def load_active_features() -> list[str]:
    """Return the active version's feature list.

    Returns:
        Ordered feature names.

    Raises:
        FeatureError: If no version is active.
    """
    version = active_version()
    if version is None:
        raise FeatureError("no active feature-set version; call activate() first")
    return list(read_meta(version).features)


def load_version_features(version: str) -> list[str]:
    """Return a specific version's feature list.

    Args:
        version: Semver string.

    Returns:
        Ordered feature names.

    Raises:
        FeatureError: If the version does not exist or has no features.
    """
    meta = read_meta(version)
    if not meta.features:
        raise FeatureError(f"version {version} has no features")
    return list(meta.features)


def describe() -> dict[str, Any]:
    """Return a compact overview of the registry.

    Returns:
        Dict with ``active``, ``versions`` (list of meta dicts), and
        ``total_versions``.
    """
    versions = list_versions()
    return {
        "active": active_version(),
        "total_versions": len(versions),
        "versions": [read_meta(v).as_dict() for v in versions],
    }


def remove_version(version: str) -> None:
    """Delete a feature-set version from the registry.

    Args:
        version: Semver string.

    Raises:
        FeatureError: If the version does not exist or is active.

    Side effects:
        Removes the version directory.
    """
    if active_version() == version:
        raise FeatureError(f"refusing to remove active version {version}")
    version_dir = _version_dir(version)
    if not version_dir.exists():
        raise FeatureError(f"version {version} does not exist")
    shutil.rmtree(version_dir)
    _LOG.info("feature set removed", extra={"version": version})


def path_for(version: str) -> Path:
    """Return the version's on-disk directory path.

    Args:
        version: Semver string.

    Returns:
        Absolute path (may not exist yet).
    """
    return _version_dir(version)


def rel_path_for(version: str) -> str:
    """Return the repo-relative path of a version's directory.

    Args:
        version: Semver string.

    Returns:
        POSIX-style relative path string.
    """
    return rel(_version_dir(version))