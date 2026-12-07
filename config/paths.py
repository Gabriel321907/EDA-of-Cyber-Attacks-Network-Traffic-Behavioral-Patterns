# FILE: config/paths.py
"""Centralised path resolution for the CybersecurityEDA repository.

Every module resolves filesystem paths through this module. No other module
hardcodes filesystem locations. All paths are resolved relative to the
repository root, which is derived from this file's location
(``<repo_root>/config/paths.py``). This makes the project portable across
Linux, macOS and Windows.

Synopsis objective served: Reproducibility & operational hygiene (R10).

Side effects: creates the standard directory tree on first import if missing.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Final

# --------------------------------------------------------------------------- #
# Repo root: config/paths.py -> parent is config/ -> parent is repo root.
# --------------------------------------------------------------------------- #
_REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent


class Paths:
    """Container of canonical project paths.

    Attributes are resolved once at import time; consumers should import the
    module-level singleton ``PATHS`` rather than instantiating this class.
    """

    def __init__(self, repo_root: Path) -> None:
        self.repo_root: Path = repo_root

        # --- data ----------------------------------------------------------- #
        self.data: Path = repo_root / "data"
        self.data_raw: Path = self.data / "raw"
        self.data_interim: Path = self.data / "interim"
        self.data_processed: Path = self.data / "processed"
        self.data_samples: Path = self.data / "samples"

        # --- artifacts ------------------------------------------------------ #
        self.artifacts: Path = repo_root / "artifacts"
        self.artifacts_figures: Path = self.artifacts / "figures"
        self.artifacts_reports: Path = self.artifacts / "reports"
        self.artifacts_models: Path = self.artifacts / "models"
        self.artifacts_features: Path = self.artifacts / "features"
        self.artifacts_explain: Path = self.artifacts / "explain"
        self.artifacts_logs: Path = self.artifacts / "logs"
        self.artifacts_ingest_rejects: Path = self.artifacts / "ingest_rejects.parquet"
        self.artifacts_ingest_audit: Path = self.artifacts / "ingest_audit.parquet"

        # --- config --------------------------------------------------------- #
        self.config: Path = repo_root / "config"
        self.config_yaml: Path = self.config / "config.yaml"
        self.labels_yaml: Path = self.config / "labels.yaml"
        self.models_yaml: Path = self.config / "models.yaml"

        # --- docs ----------------------------------------------------------- #
        self.docs: Path = repo_root / "docs"

        # --- sources (for git-hash provenance) ------------------------------ #
        self.src: Path = repo_root / "src"

        # --- manifest ------------------------------------------------------- #
        self.sample_manifest: Path = self.data_samples / "manifest.json"

    def ensure(self) -> None:
        """Create every directory the pipeline may write into.

        Side effects:
            Creates missing directories (idempotent). Does NOT create
            ``data/raw`` — that is user-provided.
        """
        for directory in (
            self.data_interim,
            self.data_processed,
            self.data_samples,
            self.artifacts_figures,
            self.artifacts_reports,
            self.artifacts_models,
            self.artifacts_features,
            self.artifacts_explain,
            self.artifacts_logs,
        ):
            directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------------------------- #
# Singleton.
# --------------------------------------------------------------------------- #
PATHS: Final[Paths] = Paths(_REPO_ROOT)


def resolve(relative: str | os.PathLike[str]) -> Path:
    """Resolve a repo-relative path to an absolute :class:`Path`.

    Args:
        relative: A path expressed relative to the repository root.

    Returns:
        Absolute path rooted at ``PATHS.repo_root``.

    Raises:
        ValueError: If ``relative`` is absolute.
    """
    p = Path(relative)
    if p.is_absolute():
        raise ValueError(f"Refusing to resolve absolute path: {p}")
    return (PATHS.repo_root / p).resolve()


def rel(path: Path) -> str:
    """Return ``path`` relative to the repository root, as POSIX string.

    Args:
        path: Any path (typically absolute).

    Returns:
        POSIX-style relative path suitable for logs and JSON sidecars.
    """
    try:
        return path.resolve().relative_to(PATHS.repo_root).as_posix()
    except ValueError:
        return path.as_posix()


# Create the standard tree on import so that downstream modules can write
# without each one calling ``PATHS.ensure()``.
PATHS.ensure()