# FILE: src/registry/model_store.py
"""Versioned model artifact store.

Manages the on-disk layout::

    artifacts/models/<family>/<name>/<semver>/
        metadata.json      # registry metadata (see below)
        metrics.json       # metrics dict from the last evaluation
        <artifact files>   # per-family files (e.g. model.joblib, weights, ...)

Provides:

* :meth:`ModelStore.publish` — write a new version directory atomically,
  copying the artifact files from a staging directory.
* :meth:`ModelStore.load_metadata` — read the metadata sidecar.
* :meth:`ModelStore.list_versions` — enumerate versions for a model.
* :meth:`ModelStore.promote` — compare macro-F1 and promote the latest
  version only if it meets the config-defined promotion rule.
* :meth:`ModelStore.active_version` — read the active pointer.
* :meth:`ModelStore.activate` — write the active pointer.

The store is intentionally filesystem-only; there is no database. The
metadata sidecar includes the dataset manifest SHA, git commit, params,
and a per-version metrics dict.

Synopsis objective served: §4.11 registry; reproducibility.

Side effects: writes directories and JSON files under
``artifacts/models/``.
"""

from __future__ import annotations

import datetime as _dt
import json
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

from config.paths import PATHS, rel
from src.utils.hash import hash_git_state, sha256_file
from src.utils.io import read_json, write_json
from src.utils.logger import get_logger
from src.utils.validate import RegistryError

_LOG = get_logger("registry.model_store")

MODELS_ROOT: Path = PATHS.artifacts_models

_PROMOTE_METRIC_DEFAULT = "macro_f1"
_MIN_IMPROVEMENT_DEFAULT = 0.001


# --------------------------------------------------------------------------- #
# Dataclass
# --------------------------------------------------------------------------- #
@dataclass
class ModelMetadata:
    """Metadata sidecar for a published model version.

    Attributes:
        family: Model family (``"nlp"``, ``"deep"``, ``"ann"``,
            ``"classical"``).
        name: Model name (e.g. ``"flowlang_linear"``).
        version: Semver of this artifact.
        created_at: ISO-8601 timestamp.
        dataset_manifest_sha: SHA-256 of the sample manifest at publish
            time.
        git_commit: Git commit hash.
        git_branch: Git branch name.
        params: Serialised model/training config.
        metrics: Aggregate metrics dict.
        notes: Free-form notes.
        artifact_files: List of artifact filenames stored in this
            version directory.
        extra: Optional additional metadata.
    """

    family: str
    name: str
    version: str
    created_at: str = field(
        default_factory=lambda: _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    )
    dataset_manifest_sha: str = ""
    git_commit: str = ""
    git_branch: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)
    notes: str = ""
    artifact_files: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable view.

        Returns:
            Dict of all fields.
        """
        return asdict(self)


# --------------------------------------------------------------------------- #
# Store
# --------------------------------------------------------------------------- #
class ModelStore:
    """Filesystem-backed versioned model store.

    Args:
        root: Optional override of :data:`MODELS_ROOT`.
    """

    def __init__(self, root: Path | None = None) -> None:
        self.root: Path = root or MODELS_ROOT
        self.root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ #
    # Path resolution
    # ------------------------------------------------------------------ #
    def model_dir(self, family: str, name: str) -> Path:
        """Return the ``<root>/<family>/<name>`` directory.

        Args:
            family: Model family.
            name: Model name.

        Returns:
            Absolute path (may not exist yet).
        """
        return self.root / family / name

    def version_dir(self, family: str, name: str, version: str) -> Path:
        """Return the ``<root>/<family>/<name>/<version>`` directory.

        Args:
            family: Model family.
            name: Model name.
            version: Semver string.

        Returns:
            Absolute path (may not exist yet).

        Raises:
            RegistryError: If ``version`` contains path separators.
        """
        _validate_version(version)
        return self.model_dir(family, name) / version

    def active_pointer_path(self, family: str, name: str) -> Path:
        """Return the path of the active pointer file.

        Args:
            family: Model family.
            name: Model name.

        Returns:
            Absolute path to ``active.json``.
        """
        return self.model_dir(family, name) / "active.json"

    # ------------------------------------------------------------------ #
    # Publish
    # ------------------------------------------------------------------ #
    def publish(self,
                family: str,
                name: str,
                version: str,
                staging_dir: Path,
                metrics: Mapping[str, float] | None = None,
                params: Mapping[str, Any] | None = None,
                notes: str = "",
                extra: Mapping[str, Any] | None = None) -> ModelMetadata:
        """Publish a model version by copying ``staging_dir`` into the store.

        Args:
            family: Model family.
            name: Model name.
            version: Semver string.
            staging_dir: Directory containing the artifact files.
            metrics: Optional metrics dict to persist.
            params: Optional training/architecture params.
            notes: Free-form notes.
            extra: Additional metadata.

        Returns:
            The persisted :class:`ModelMetadata`.

        Raises:
            RegistryError: If the version already exists, the staging dir
                is missing, or the copy fails.

        Side effects:
            Creates the version directory and its metadata.json sidecar.
            The write is atomic: the artifact files are copied into a
            temp dir then renamed into place.
        """
        if not staging_dir.exists() or not staging_dir.is_dir():
            raise RegistryError(f"staging directory not found: {rel(staging_dir)}")
        target = self.version_dir(family, name, version)
        if target.exists():
            raise RegistryError(
                f"version {family}/{name}/{version} already exists"
            )
        self.model_dir(family, name).mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=".publish_", dir=str(self.model_dir(family, name))))
        try:
            artifact_files: list[str] = []
            for entry in sorted(staging_dir.rglob("*")):
                if not entry.is_file():
                    continue
                relative = entry.relative_to(staging_dir)
                destination = tmp / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(entry, destination)
                artifact_files.append(str(relative).replace("\\", "/"))
            meta = ModelMetadata(
                family=str(family),
                name=str(name),
                version=str(version),
                dataset_manifest_sha=_manifest_sha(),
                git_commit=str(hash_git_state(PATHS.repo_root).get("commit", "")),
                git_branch=str(hash_git_state(PATHS.repo_root).get("branch", "")),
                params=dict(params or {}),
                metrics={k: float(v) for k, v in (metrics or {}).items() if _is_num(v)},
                notes=str(notes),
                artifact_files=artifact_files,
                extra=dict(extra or {}),
            )
            write_json(meta.as_dict(), tmp / "metadata.json", indent=2)
            write_json({"metrics": meta.metrics}, tmp / "metrics.json", indent=2)
            os_replace(tmp, target)
        except Exception as exc:  # noqa: BLE001
            shutil.rmtree(tmp, ignore_errors=True)
            raise RegistryError(f"failed publishing {family}/{name}/{version}: {exc}") from exc
        _LOG.info(
            "model version published",
            extra={"family": family, "model_name": name, "version": version,
                   "n_files": len(meta.artifact_files)},
        )
        return meta

    # ------------------------------------------------------------------ #
    # Reading
    # ------------------------------------------------------------------ #
    def load_metadata(self, family: str, name: str, version: str) -> ModelMetadata:
        """Return the metadata sidecar for a version.

        Args:
            family: Model family.
            name: Model name.
            version: Semver string.

        Returns:
            The :class:`ModelMetadata`.

        Raises:
            RegistryError: If the file is missing or malformed.
        """
        path = self.version_dir(family, name, version) / "metadata.json"
        if not path.exists():
            raise RegistryError(f"metadata.json not found: {rel(path)}")
        try:
            payload = read_json(path)
        except Exception as exc:  # noqa: BLE001
            raise RegistryError(f"failed reading metadata: {exc}") from exc
        if not isinstance(payload, dict):
            raise RegistryError(f"metadata is not a mapping: {rel(path)}")
        try:
            return ModelMetadata(**{
                k: payload[k] for k in payload
                if k in ModelMetadata.__dataclass_fields__  # type: ignore[attr-defined]
            })
        except TypeError as exc:
            raise RegistryError(f"invalid metadata: {exc}") from exc

    def load_metrics(self, family: str, name: str, version: str) -> dict[str, float]:
        """Return the metrics dict for a version.

        Args:
            family: Model family.
            name: Model name.
            version: Semver string.

        Returns:
            Metrics mapping (empty if the file is missing).
        """
        path = self.version_dir(family, name, version) / "metrics.json"
        if not path.exists():
            return {}
        try:
            payload = read_json(path)
        except Exception:  # noqa: BLE001
            return {}
        if isinstance(payload, dict):
            inner = payload.get("metrics")
            if isinstance(inner, dict):
                return {str(k): float(v) for k, v in inner.items() if _is_num(v)}
        return {}

    def list_versions(self, family: str, name: str) -> list[str]:
        """Return the sorted list of versions for a model.

        Args:
            family: Model family.
            name: Model name.

        Returns:
            Sorted semver strings (empty if the model has no versions).
        """
        directory = self.model_dir(family, name)
        if not directory.exists():
            return []
        versions = [
            p.name for p in directory.iterdir()
            if p.is_dir() and (p / "metadata.json").exists()
        ]

        def _key(v: str) -> tuple[int, int, int]:
            try:
                return tuple(int(x) for x in v.split("."))  # type: ignore[return-value]
            except ValueError:
                return (0, 0, 0)

        return sorted(versions, key=_key)

    def list_models(self, family: str | None = None) -> list[str]:
        """Return the list of published model names.

        Args:
            family: Optional family filter.

        Returns:
            Sorted model names.
        """
        if family is not None:
            family_dir = self.root / family
            if not family_dir.exists():
                return []
            return sorted(
                p.name for p in family_dir.iterdir()
                if p.is_dir() and (p / "active.json").exists() or
                   (p.is_dir() and any(c.is_dir() for c in p.iterdir()))
            )
        out: list[str] = []
        if not self.root.exists():
            return out
        for family_dir in sorted(self.root.iterdir()):
            if not family_dir.is_dir():
                continue
            for model_dir in sorted(family_dir.iterdir()):
                if model_dir.is_dir() and any(
                    (c / "metadata.json").exists() for c in model_dir.iterdir() if c.is_dir()
                ):
                    out.append(str(model_dir.relative_to(self.root)).replace("\\", "/"))
        return out

    # ------------------------------------------------------------------ #
    # Active pointer
    # ------------------------------------------------------------------ #
    def active_version(self, family: str, name: str) -> str | None:
        """Return the active version for a model.

        Args:
            family: Model family.
            name: Model name.

        Returns:
            Semver string, or ``None`` if no pointer is set.
        """
        path = self.active_pointer_path(family, name)
        if not path.exists():
            return None
        try:
            payload = read_json(path)
        except Exception:  # noqa: BLE001
            return None
        if isinstance(payload, dict):
            value = payload.get("active")
            if isinstance(value, str) and self.version_dir(family, name, value).exists():
                return value
        return None

    def activate(self, family: str, name: str, version: str) -> None:
        """Write the active pointer for a model.

        Args:
            family: Model family.
            name: Model name.
            version: Semver string.

        Raises:
            RegistryError: If the version does not exist.

        Side effects:
            Writes ``active.json`` in the model directory.
        """
        target = self.version_dir(family, name, version)
        if not target.exists():
            raise RegistryError(f"cannot activate missing version {version}")
        write_json(
            {
                "active": version,
                "activated_at": _dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
            },
            self.active_pointer_path(family, name),
            indent=2,
        )
        _LOG.info(
            "model activated",
            extra={"family": family, "model_name": name, "version": version},
        )

    # ------------------------------------------------------------------ #
    # Promotion gate
    # ------------------------------------------------------------------ #
    def promote(self,
                family: str,
                name: str,
                version: str,
                metric: str | None = None,
                min_improvement: float | None = None,
                force: bool = False) -> bool:
        """Promote ``version`` to active if it beats the current active model.

        Args:
            family: Model family.
            name: Model name.
            version: Semver of the candidate.
            metric: Metric used for the gate. Defaults to
                ``config.models.yaml:registry.metric`` (``"macro_f1"``).
            min_improvement: Required improvement over the current
                active metric. Defaults to ``registry.min_improvement``.
            force: If ``True``, promotes regardless of the comparison.

        Returns:
            ``True`` if the version was promoted (or ``force=True``).

        Raises:
            RegistryError: If the candidate version is missing or has no
                metrics file.

        Side effects:
            On success, writes the active pointer.
        """
        candidate_meta = self.load_metadata(family, name, version)
        if not candidate_meta.metrics:
            raise RegistryError(
                f"version {family}/{name}/{version} has no metrics to gate on"
            )
        resolved_metric = metric or _config_metric()
        resolved_min_improvement = (
            float(min_improvement) if min_improvement is not None
            else _config_min_improvement()
        )
        if resolved_metric not in candidate_meta.metrics:
            raise RegistryError(
                f"metric {resolved_metric!r} missing from candidate {version}"
            )
        current = self.active_version(family, name)
        if current is None or force:
            self.activate(family, name, version)
            _LOG.info(
                "promotion (no active or forced)",
                extra={"family": family, "model_name": name, "version": version,
                       "metric": resolved_metric, "force": force},
            )
            return True
        current_meta = self.load_metadata(family, name, current)
        if resolved_metric not in current_meta.metrics:
            # Current has no comparable metric: promote.
            self.activate(family, name, version)
            return True
        improvement = float(candidate_meta.metrics[resolved_metric]) - float(
            current_meta.metrics[resolved_metric]
        )
        if improvement >= resolved_min_improvement:
            self.activate(family, name, version)
            _LOG.info(
                "promotion (improved)",
                extra={"family": family, "model_name": name, "version": version,
                       "metric": resolved_metric, "improvement": improvement},
            )
            return True
        _LOG.info(
            "promotion rejected (no improvement)",
            extra={"family": family, "model_name": name, "version": version,
                   "metric": resolved_metric, "improvement": improvement},
        )
        return False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _validate_version(version: str) -> None:
    """Raise if ``version`` is not a plain semver string.

    Args:
        version: Candidate version.

    Raises:
        RegistryError: If invalid.
    """
    if not version or "/" in version or "\\" in version or ".." in version:
        raise RegistryError(f"invalid version string: {version!r}")


def _is_num(value: Any) -> bool:
    """Return ``True`` if ``value`` is a finite number.

    Args:
        value: Any value.

    Returns:
        Boolean flag.
    """
    try:
        import math

        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _manifest_sha() -> str:
    """Return the SHA-256 of the sample manifest, or empty string.

    Returns:
        Hex digest.
    """
    path = PATHS.sample_manifest
    if not path.exists():
        return ""
    try:
        return sha256_file(path)
    except Exception:  # noqa: BLE001
        return ""


def _config_metric() -> str:
    """Return the configured registry promotion metric.

    Returns:
        Metric name (defaults to ``"macro_f1"``).
    """
    try:
        from src.utils.io import load_models_config

        cfg = load_models_config()
        block = cfg.get("registry", {}) or {}
        return str(block.get("metric", _PROMOTE_METRIC_DEFAULT))
    except Exception:  # noqa: BLE001
        return _PROMOTE_METRIC_DEFAULT


def _config_min_improvement() -> float:
    """Return the configured minimum improvement for promotion.

    Returns:
        Float (defaults to ``0.001``).
    """
    try:
        from src.utils.io import load_models_config

        cfg = load_models_config()
        block = cfg.get("registry", {}) or {}
        return float(block.get("min_improvement", _MIN_IMPROVEMENT_DEFAULT))
    except Exception:  # noqa: BLE001
        return _MIN_IMPROVEMENT_DEFAULT


def os_replace(source: Path, destination: Path) -> None:
    """Move ``source`` to ``destination`` atomically.

    Args:
        source: Existing directory.
        destination: Destination directory (must not exist).

    Raises:
        RegistryError: If the move fails.
    """
    try:
        source.rename(destination)
    except OSError as exc:
        raise RegistryError(f"failed to move {rel(source)} -> {rel(destination)}: {exc}") from exc


# --------------------------------------------------------------------------- #
# Module-level convenience
# --------------------------------------------------------------------------- #
def default_store() -> ModelStore:
    """Return a :class:`ModelStore` rooted at :data:`MODELS_ROOT`.

    Returns:
        A configured store.
    """
    return ModelStore(MODELS_ROOT)


def describe_store(store: ModelStore | None = None) -> dict[str, Any]:
    """Return a compact summary of the store contents.

    Args:
        store: Optional store instance.

    Returns:
        Dict with ``families``, ``models``, and ``versions_per_model``.
    """
    instance = store or default_store()
    summary: dict[str, Any] = {"families": {}, "models": [], "versions_per_model": {}}
    if not instance.root.exists():
        return summary
    for family_dir in sorted(instance.root.iterdir()):
        if not family_dir.is_dir():
            continue
        families_models: list[str] = []
        for model_dir in sorted(family_dir.iterdir()):
            if not model_dir.is_dir():
                continue
            family_name = f"{family_dir.name}/{model_dir.name}"
            versions = instance.list_versions(family_dir.name, model_dir.name)
            if versions:
                families_models.append(model_dir.name)
                summary["versions_per_model"][family_name] = versions
                summary["models"].append(family_name)
        summary["families"][family_dir.name] = families_models
    return summary