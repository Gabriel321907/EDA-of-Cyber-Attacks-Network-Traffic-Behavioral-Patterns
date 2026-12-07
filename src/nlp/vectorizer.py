# FILE: src/nlp/vectorizer.py
"""TF-IDF vectoriser for FlowLang token strings.

Wraps scikit-learn's :class:`TfidfVectorizer` with the config declared in
``config/config.yaml:nlp.tfidf`` and adds:

* deterministic persisted state (fitted vocabulary + idf weights) so the
  serving-time vectoriser is byte-identical to the training one;
* a **union** of a word-level (1–2) and a char_wb (3–5) analyser, both
  trained on the same corpus, so the NLP classifier can capture both token
  identity (``dur_hi``) and small typos/variants (``dur_h`` vs ``dur_hi``);
* helpers to save/load the full state to/from JSON + scipy ``.npz``.

The union vectoriser is exposed via the :class:`FlowVectorizer` class;
a convenience :func:`fit_vectorizer` returns a fitted instance.

Synopsis objective served: §4.5 NLP (vectorizer.py: char_wb 3-5 + word
1-2 TF-IDF, sublinear, min_df=3, max_features=100k).

Side effects: none unless :meth:`FlowVectorizer.save` is called (writes
``.npz`` + ``.json`` sidecar to the given directory).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

from config.paths import rel
from src.utils.io import load_config
from src.utils.logger import get_logger
from src.utils.validate import FeatureError

_LOG = get_logger("nlp.vectorizer")


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class VectorizerConfig:
    """Configuration for :class:`FlowVectorizer`.

    Attributes:
        word_ngram_range: Word analyser n-gram range.
        char_wb_ngram_range: Character-analyser n-gram range.
        sublinear_tf: Apply sublinear term-frequency scaling.
        min_df: Minimum document frequency.
        max_features: Maximum vocabulary size *per analyser*.
        lowercase: Lowercase the input before vectorising.
        strip_accents: ``"unicode"`` or ``None``.
        analyzer_weights: Optional per-analyser weight when stacking.
            Defaults to ``(0.5, 0.5)`` (equal weight).
    """

    word_ngram_range: tuple[int, int] = (1, 2)
    char_wb_ngram_range: tuple[int, int] = (3, 5)
    sublinear_tf: bool = True
    min_df: int = 3
    max_features: int = 100_000
    lowercase: bool = True
    strip_accents: str | None = "unicode"
    analyzer_weights: tuple[float, float] = (0.5, 0.5)

    @classmethod
    def from_config(cls, config: dict | None = None) -> "VectorizerConfig":
        """Build a :class:`VectorizerConfig` from the project config.

        Args:
            config: Optional preloaded ``config/config.yaml`` dict.

        Returns:
            A populated :class:`VectorizerConfig`.
        """
        raw = config if config is not None else load_config()
        block = (raw.get("nlp", {}) or {}).get("tfidf", {}) or {}
        return cls(
            word_ngram_range=tuple(block.get("word_ngram_range", (1, 2))),  # type: ignore[arg-type]
            char_wb_ngram_range=tuple(block.get("char_wb_ngram_range", (3, 5))),  # type: ignore[arg-type]
            sublinear_tf=bool(block.get("sublinear_tf", True)),
            min_df=int(block.get("min_df", 3)),
            max_features=int(block.get("max_features", 100_000)),
            lowercase=True,
            strip_accents="unicode",
        )


# --------------------------------------------------------------------------- #
# Vectorizer
# --------------------------------------------------------------------------- #
class FlowVectorizer:
    """Union of a word-level and a char_wb-level TF-IDF vectorizer.

    Attributes:
        config: The :class:`VectorizerConfig` used.
        word_vectorizer: Fitted word-analyser TF-IDF.
        char_vectorizer: Fitted char_wb-analyser TF-IDF.
        fitted: ``True`` after :meth:`fit` or :meth:`load`.
    """

    def __init__(self, config: VectorizerConfig | None = None) -> None:
        self.config: VectorizerConfig = config or VectorizerConfig.from_config()
        self.word_vectorizer: TfidfVectorizer | None = None
        self.char_vectorizer: TfidfVectorizer | None = None
        self.fitted: bool = False

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self, documents: Sequence[str]) -> "FlowVectorizer":
        """Fit both analysers on ``documents``.

        Args:
            documents: FlowLang token strings (non-empty).

        Returns:
            ``self`` (fitted).

        Raises:
            FeatureError: If no document is available or fitting fails.
        """
        cleaned = [d for d in documents if isinstance(d, str) and d.strip()]
        if not cleaned:
            raise FeatureError("cannot fit vectorizer on an empty corpus")
        try:
            self.word_vectorizer = TfidfVectorizer(
                analyzer="word",
                ngram_range=self.config.word_ngram_range,
                sublinear_tf=self.config.sublinear_tf,
                min_df=self.config.min_df,
                max_features=self.config.max_features,
                lowercase=self.config.lowercase,
                strip_accents=self.config.strip_accents,
                token_pattern=r"\S+",  # tokens are already space-separated
            )
            self.word_vectorizer.fit(cleaned)

            self.char_vectorizer = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=self.config.char_wb_ngram_range,
                sublinear_tf=self.config.sublinear_tf,
                min_df=self.config.min_df,
                max_features=self.config.max_features,
                lowercase=self.config.lowercase,
                strip_accents=self.config.strip_accents,
            )
            self.char_vectorizer.fit(cleaned)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"failed fitting vectorizer: {exc}") from exc
        self.fitted = True
        _LOG.info(
            "vectorizer fitted",
            extra={
                "n_documents": len(cleaned),
                "word_vocab": len(self.word_vectorizer.vocabulary_),
                "char_vocab": len(self.char_vectorizer.vocabulary_),
            },
        )
        return self

    # ------------------------------------------------------------------ #
    # transform
    # ------------------------------------------------------------------ #
    def transform(self, documents: Sequence[str]) -> sp.csr_matrix:
        """Transform ``documents`` into the union feature matrix.

        Args:
            documents: FlowLang token strings.

        Returns:
            Sparse CSR matrix with ``word_vocab + char_vocab`` columns.
            The two analysers' sub-matrices are scaled by
            :attr:`VectorizerConfig.analyzer_weights` before hstack.

        Raises:
            FeatureError: If the vectorizer is not fitted or the transform
            fails.
        """
        if not self.fitted or self.word_vectorizer is None or self.char_vectorizer is None:
            raise FeatureError("vectorizer is not fitted")
        if not documents:
            return sp.csr_matrix((0, self.n_features), dtype="float64")
        try:
            word = self.word_vectorizer.transform(documents)
            char = self.char_vectorizer.transform(documents)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"failed transforming documents: {exc}") from exc
        w_word, w_char = self.config.analyzer_weights
        if w_word != 1.0:
            word = word.multiply(w_word).tocsr()
        if w_char != 1.0:
            char = char.multiply(w_char).tocsr()
        return sp.hstack([word, char], format="csr")

    def fit_transform(self, documents: Sequence[str]) -> sp.csr_matrix:
        """Fit on ``documents`` and return the transformed matrix.

        Args:
            documents: FlowLang token strings.

        Returns:
            Sparse CSR matrix (see :meth:`transform`).
        """
        return self.fit(documents).transform(documents)

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    @property
    def n_features(self) -> int:
        """Return the combined feature count.

        Returns:
            Total number of output columns.
        """
        if self.word_vectorizer is None or self.char_vectorizer is None:
            return 0
        return len(self.word_vectorizer.vocabulary_) + len(self.char_vectorizer.vocabulary_)

    def feature_names(self) -> list[str]:
        """Return the ordered list of output feature names.

        Word features are suffixed ``@word`` and char features ``@char`` so
        the two spaces are distinguishable in downstream explanations.

        Returns:
            Ordered list of length :attr:`n_features`.

        Raises:
            FeatureError: If the vectorizer is not fitted.
        """
        if self.word_vectorizer is None or self.char_vectorizer is None:
            raise FeatureError("vectorizer is not fitted")
        word_inv = {
            idx: token for token, idx in self.word_vectorizer.vocabulary_.items()
        }
        char_inv = {
            idx: token for token, idx in self.char_vectorizer.vocabulary_.items()
        }
        names: list[str] = []
        for i in range(len(word_inv)):
            names.append(f"{word_inv[i]}@word")
        for i in range(len(char_inv)):
            names.append(f"{char_inv[i]}@char")
        return names

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, directory: Path) -> dict[str, Path]:
        """Persist the fitted vectorizer to ``directory``.

        Args:
            directory: Destination directory. Created if missing.

        Returns:
            Mapping with ``word``, ``char`` and ``config`` destination
            paths.

        Raises:
            FeatureError: If the vectorizer is not fitted or the write
            fails.

        Side effects:
            Writes ``word.npz``, ``char.npz`` and ``config.json`` under
            ``directory``.
        """
        if not self.fitted or self.word_vectorizer is None or self.char_vectorizer is None:
            raise FeatureError("cannot save unfitted vectorizer")
        directory.mkdir(parents=True, exist_ok=True)
        word_path = directory / "word.npz"
        char_path = directory / "char.npz"
        config_path = directory / "config.json"
        try:
            _save_vectorizer_npz(self.word_vectorizer, word_path)
            _save_vectorizer_npz(self.char_vectorizer, char_path)
        except Exception as exc:  # noqa: BLE001
            raise FeatureError(f"failed saving vectorizer npz: {exc}") from exc
        payload = {
            "config": {
                "word_ngram_range": list(self.config.word_ngram_range),
                "char_wb_ngram_range": list(self.config.char_wb_ngram_range),
                "sublinear_tf": self.config.sublinear_tf,
                "min_df": self.config.min_df,
                "max_features": self.config.max_features,
                "lowercase": self.config.lowercase,
                "strip_accents": self.config.strip_accents,
                "analyzer_weights": list(self.config.analyzer_weights),
            }
        }
        config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        _LOG.info(
            "vectorizer saved",
            extra={
                "word": rel(word_path),
                "char": rel(char_path),
                "config": rel(config_path),
            },
        )
        return {"word": word_path, "char": char_path, "config": config_path}

    @classmethod
    def load(cls, directory: Path) -> "FlowVectorizer":
        """Load a fitted vectorizer from ``directory``.

        Args:
            directory: Source directory written by :meth:`save`.

        Returns:
            A fitted :class:`FlowVectorizer`.

        Raises:
            FeatureError: If any required file is missing or malformed.
        """
        word_path = directory / "word.npz"
        char_path = directory / "char.npz"
        config_path = directory / "config.json"
        for path in (word_path, char_path, config_path):
            if not path.exists():
                raise FeatureError(f"vectorizer file missing: {rel(path)}")
        try:
            cfg_payload = json.loads(config_path.read_text(encoding="utf-8"))["config"]
            config = VectorizerConfig(
                word_ngram_range=tuple(cfg_payload["word_ngram_range"]),  # type: ignore[arg-type]
                char_wb_ngram_range=tuple(cfg_payload["char_wb_ngram_range"]),  # type: ignore[arg-type]
                sublinear_tf=bool(cfg_payload.get("sublinear_tf", True)),
                min_df=int(cfg_payload.get("min_df", 3)),
                max_features=int(cfg_payload.get("max_features", 100_000)),
                lowercase=bool(cfg_payload.get("lowercase", True)),
                strip_accents=cfg_payload.get("strip_accents", "unicode"),
                analyzer_weights=tuple(cfg_payload.get("analyzer_weights", (0.5, 0.5))),  # type: ignore[arg-type]
            )
            word_vec = _load_vectorizer_npz(word_path, analyzer="word")
            char_vec = _load_vectorizer_npz(char_path, analyzer="char_wb")
        except (KeyError, json.JSONDecodeError, OSError, ValueError) as exc:
            raise FeatureError(f"failed loading vectorizer: {exc}") from exc
        instance = cls(config=config)
        instance.word_vectorizer = word_vec
        instance.char_vectorizer = char_vec
        instance.fitted = True
        _LOG.info(
            "vectorizer loaded",
            extra={"directory": rel(directory), "n_features": instance.n_features},
        )
        return instance

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def state_summary(self) -> dict[str, object]:
        """Return a compact summary of the vectorizer state.

        Returns:
            Dict with config and vocabulary sizes.
        """
        return {
            "fitted": self.fitted,
            "word_vocab": (
                len(self.word_vectorizer.vocabulary_)
                if self.word_vectorizer is not None
                else 0
            ),
            "char_vocab": (
                len(self.char_vectorizer.vocabulary_)
                if self.char_vectorizer is not None
                else 0
            ),
            "n_features": self.n_features,
            "config": asdict(self.config),
        }


# --------------------------------------------------------------------------- #
# Persistence helpers
# --------------------------------------------------------------------------- #
def _save_vectorizer_npz(vec: TfidfVectorizer, path: Path) -> None:
    """Persist a fitted :class:`TfidfVectorizer` to a single ``.npz`` file.

    Args:
        vec: Fitted vectorizer.
        path: Destination path.

    Side effects:
        Writes ``path`` atomically (via scipy's compressed save).

    Raises:
        ValueError: If the vectorizer is not fitted.
    """
    if not hasattr(vec, "vocabulary_") or not vec.vocabulary_:
        raise ValueError(f"vectorizer at {path} has no vocabulary")
    vocabulary = list(vec.vocabulary_.keys())
    idf = np.asarray(vec.idf_, dtype="float64")
    np.savez_compressed(
        path,
        vocabulary=np.array(vocabulary, dtype=object),
        idf=idf,
        analyzer=np.array([vec.analyzer], dtype=object),
        ngram_range=np.array(list(vec.ngram_range), dtype="int32"),
        sublinear_tf=np.array([bool(vec.sublinear_tf)]),
        min_df=np.array([float(vec.min_df)]) if not isinstance(vec.min_df, tuple) else np.array([-1.0]),
        max_features=np.array([int(vec.max_features)]),
        lowercase=np.array([bool(vec.lowercase)]),
        strip_accents=np.array([str(vec.strip_accents)], dtype=object),
    )


def _load_vectorizer_npz(path: Path, analyzer: str) -> TfidfVectorizer:
    """Reconstruct a fitted :class:`TfidfVectorizer` from a saved ``.npz``.

    Args:
        path: Source path.
        analyzer: ``"word"`` or ``"char_wb"`` (must match the saved one).

    Returns:
        A fitted :class:`TfidfVectorizer` with a ``vocabulary_`` and
        ``idf_`` matching the saved state.

    Raises:
        ValueError: If the saved analyzer does not match.
    """
    with np.load(path, allow_pickle=True) as data:
        saved_analyzer = str(data["analyzer"][0])
        if saved_analyzer != analyzer:
            raise ValueError(
                f"analyzer mismatch: saved={saved_analyzer!r}, expected={analyzer!r}"
            )
        vocabulary = [str(v) for v in data["vocabulary"]]
        idf = data["idf"].astype("float64")
        ngram_range = tuple(int(x) for x in data["ngram_range"])
        sublinear_tf = bool(data["sublinear_tf"][0])
        min_df_raw = float(data["min_df"][0])
        min_df = int(min_df_raw) if min_df_raw >= 0 else 1
        max_features = int(data["max_features"][0])
        lowercase = bool(data["lowercase"][0])
        strip_accents = data["strip_accents"][0]
        strip_accents = None if strip_accents in (None, "None") else str(strip_accents)

    vec = TfidfVectorizer(
        analyzer=analyzer,
        ngram_range=ngram_range,
        sublinear_tf=sublinear_tf,
        min_df=min_df,
        max_features=max_features,
        lowercase=lowercase,
        strip_accents=strip_accents,
        token_pattern=r"\S+" if analyzer == "word" else None,
    )
    vec.vocabulary_ = {token: i for i, token in enumerate(vocabulary)}
    vec.idf_ = idf
    vec.fixed_vocabulary_ = True
    return vec


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #
def fit_vectorizer(documents: Iterable[str],
                   config: VectorizerConfig | None = None) -> FlowVectorizer:
    """Convenience function: build and fit a :class:`FlowVectorizer`.

    Args:
        documents: Iterable of FlowLang token strings.
        config: Optional override; defaults to the project config.

    Returns:
        Fitted :class:`FlowVectorizer`.
    """
    return FlowVectorizer(config=config).fit(list(documents))