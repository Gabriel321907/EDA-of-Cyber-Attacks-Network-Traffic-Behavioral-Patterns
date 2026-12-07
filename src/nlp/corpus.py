# FILE: src/nlp/corpus.py
"""Attack-description knowledge base for free-text alerts.

Indexes an offline knowledge base of attack descriptions — one document per
canonical family — and provides a matcher that, given a free-text alert or
analyst note, returns the most likely families with a similarity score.

Two matchers are offered:

* :meth:`AttackCorpus.match_tfidf` — TF-IDF cosine similarity across the
  character n-gram representation. Fast, deterministic, offline.
* :meth:`AttackCorpus.match_keyword` — direct keyword / phrase hit scoring;
  useful when the alert is a short structured string.

The corpus is intentionally small (~200 lines of curated descriptions) and
stored inline so the project has no external dataset dependency for text.

Synopsis objective served: §4.5 NLP (corpus.py: alert → family matcher);
user requirement: "advanced features" for the NLP model.

Side effects: none unless :func:`load_default_corpus` is used (reads an
optional on-disk override at ``config/attack_descriptions.yaml`` if it
exists).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config.paths import PATHS, rel
from src.utils.logger import get_logger
from src.utils.validate import FeatureError

_LOG = get_logger("nlp.corpus")

# Optional override file (not part of the manifest; added so a team can
# extend the corpus without editing code).
_OVERRIDE_PATH: Path = PATHS.config / "attack_descriptions.yaml"


# --------------------------------------------------------------------------- #
# Default corpus
# --------------------------------------------------------------------------- #
_DEFAULT_DESCRIPTIONS: dict[str, str] = {
    "benign": (
        "Ordinary user traffic, health checks, web browsing, remote shell, "
        "file transfer and streaming sessions with no exploitation attempt. "
        "Balanced bidirectional packets, low flag anomaly rate, ordinary "
        "port distribution, no sustained connection storms."
    ),
    "brute_force": (
        "Repeated authentication attempts against FTP or SSH with short "
        "duration flows, small forward payloads and frequent TCP RST or "
        "SYN retries. Login storms from a single source or rotating source "
        "ports against a credential-protected service."
    ),
    "dos": (
        "Denial of service from a single origin or small set of origins. "
        "GoldenEye, Slowloris, Hulk and SlowHTTPTest produce long-held "
        "connections, high forward packet counts, low back payloads and "
        "telltale inter-arrival time patterns that exhaust the server’s "
        "socket pool or worker threads."
    ),
    "ddos": (
        "Distributed denial of service such as LOIC-UDP, LOIC-HTTP and HOIC "
        "with many concurrent sources, extremely high packet per second, "
        "dominant forward byte ratios, elevated SYN and PSH flag counts, "
        "and near zero backward payload from the victim server."
    ),
    "web": (
        "Web application attacks including cross-site scripting, SQL "
        "injection and credential brute-forcing against HTTP endpoints. "
        "Long URLs, unusual parameter encoding, repeated 4xx responses, "
        "and asymmetric payload sizes between request and response."
    ),
    "infiltration": (
        "Slow multi-stage infiltration: low volume, long duration sessions "
        "that blend with legitimate traffic, internal lateral movement, "
        "outbound connections to unknown destinations, and metadata or "
        "credential harvesting patterns."
    ),
    "botnet": (
        "Botnet command-and-control beaconing: periodic, short connections "
        "to a small set of destinations with near-identical packet sizes "
        "and timing intervals, often over non-standard ports or tunneling "
        "through HTTP/HTTPS."
    ),
    "heartbleed": (
        "Heartbleed exploitation of the TLS heartbeat extension, "
        "characterised by an oversized heartbeat request causing the "
        "victim to leak memory. Elevated response byte counts relative to "
        "request, unusual forward/backward payload asymmetry on port 443."
    ),
}


# --------------------------------------------------------------------------- #
# Result dataclasses
# --------------------------------------------------------------------------- #
@dataclass
class MatchResult:
    """One family match returned from the corpus.

    Attributes:
        family: Canonical family id.
        score: Match score in ``[0, 1]``.
        excerpt: Short excerpt of the matched description (for the
            narrative engine).
    """

    family: str
    score: float
    excerpt: str


@dataclass
class CorpusResult:
    """Full result of a corpus match.

    Attributes:
        query: The free-text alert or note.
        matches: Ranked list of :class:`MatchResult` (highest first).
        method: Which matcher produced the result
            (``"tfidf"`` or ``"keyword"``).
    """

    query: str
    matches: list[MatchResult] = field(default_factory=list)
    method: str = "tfidf"

    def top_family(self) -> str | None:
        """Return the family of the top match, if any.

        Returns:
            Family id, or ``None`` if no match exceeded zero.
        """
        return self.matches[0].family if self.matches else None


# --------------------------------------------------------------------------- #
# Corpus
# --------------------------------------------------------------------------- #
class AttackCorpus:
    """Offline attack-description corpus with TF-IDF and keyword matchers.

    Attributes:
        descriptions: Mapping ``family -> description``.
        vectorizer: Fitted :class:`TfidfVectorizer`.
        matrix: TF-IDF matrix of the descriptions (rows aligned to
            :attr:`families`).
        families: Ordered family list, aligned to :attr:`matrix`.
    """

    def __init__(self, descriptions: Mapping[str, str] | None = None) -> None:
        raw = dict(descriptions) if descriptions is not None else dict(_DEFAULT_DESCRIPTIONS)
        cleaned = {str(k): str(v).strip() for k, v in raw.items() if v and str(v).strip()}
        if not cleaned:
            raise FeatureError("attack corpus is empty")
        self.descriptions: dict[str, str] = cleaned
        self.families: list[str] = sorted(cleaned.keys())
        documents = [cleaned[f] for f in self.families]
        self.vectorizer: TfidfVectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            sublinear_tf=True,
            strip_accents="unicode",
            lowercase=True,
            min_df=1,
        )
        self.matrix = self.vectorizer.fit_transform(documents)

    # ------------------------------------------------------------------ #
    # Matchers
    # ------------------------------------------------------------------ #
    def match_tfidf(self, query: str, top_k: int = 3) -> CorpusResult:
        """Match ``query`` against the corpus using TF-IDF cosine similarity.

        Args:
            query: Free-text alert.
            top_k: Number of top families to return.

        Returns:
            A populated :class:`CorpusResult`.

        Raises:
            FeatureError: If ``query`` is empty.
        """
        text = (query or "").strip()
        if not text:
            raise FeatureError("query is empty")
        q = self.vectorizer.transform([text])
        sims = cosine_similarity(q, self.matrix).ravel()
        order = np.argsort(-sims)[: max(1, int(top_k))]
        matches: list[MatchResult] = []
        for idx in order:
            score = float(sims[int(idx)])
            if score <= 0.0:
                continue
            family = self.families[int(idx)]
            matches.append(
                MatchResult(
                    family=family,
                    score=score,
                    excerpt=_excerpt(self.descriptions[family]),
                )
            )
        return CorpusResult(query=text, matches=matches, method="tfidf")

    def match_keyword(self, query: str, top_k: int = 3) -> CorpusResult:
        """Match ``query`` using direct keyword overlap with each description.

        Args:
            query: Free-text alert.
            top_k: Number of top families to return.

        Returns:
            A populated :class:`CorpusResult`.

        Raises:
            FeatureError: If ``query`` is empty.
        """
        text = (query or "").strip()
        if not text:
            raise FeatureError("query is empty")
        q_tokens = set(_tokenise(text))
        if not q_tokens:
            return CorpusResult(query=text, matches=[], method="keyword")
        scored: list[tuple[str, float]] = []
        for family in self.families:
            description_tokens = set(_tokenise(self.descriptions[family]))
            if not description_tokens:
                continue
            intersection = q_tokens & description_tokens
            union = q_tokens | description_tokens
            jaccard = len(intersection) / max(1, len(union))
            scored.append((family, float(jaccard)))
        scored.sort(key=lambda kv: -kv[1])
        matches: list[MatchResult] = []
        for family, score in scored[: max(1, int(top_k))]:
            if score <= 0.0:
                continue
            matches.append(
                MatchResult(
                    family=family,
                    score=score,
                    excerpt=_excerpt(self.descriptions[family]),
                )
            )
        return CorpusResult(query=text, matches=matches, method="keyword")

    def match(self, query: str, top_k: int = 3,
              method: str = "tfidf") -> CorpusResult:
        """Dispatch to the requested matcher.

        Args:
            query: Free-text alert.
            top_k: Number of top families to return.
            method: ``"tfidf"`` (default) or ``"keyword"``.

        Returns:
            A populated :class:`CorpusResult`.

        Raises:
            FeatureError: If ``method`` is unknown.
        """
        if method == "tfidf":
            return self.match_tfidf(query, top_k=top_k)
        if method == "keyword":
            return self.match_keyword(query, top_k=top_k)
        raise FeatureError(f"unknown match method: {method!r}")

    # ------------------------------------------------------------------ #
    # Introspection
    # ------------------------------------------------------------------ #
    def family_descriptions(self) -> dict[str, str]:
        """Return the description mapping (copy).

        Returns:
            Dict ``family -> description``.
        """
        return dict(self.descriptions)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _tokenise(text: str) -> list[str]:
    """Split ``text`` into lowercase alphanumeric tokens.

    Args:
        text: Raw string.

    Returns:
        List of tokens (length ≥ 1 where the input is non-empty).
    """
    out: list[str] = []
    current: list[str] = []
    for ch in text.lower():
        if ch.isalnum():
            current.append(ch)
        elif current:
            out.append("".join(current))
            current.clear()
    if current:
        out.append("".join(current))
    return out


def _excerpt(text: str, length: int = 140) -> str:
    """Return a short excerpt of a description.

    Args:
        text: Full description.
        length: Maximum length.

    Returns:
        Excerpt ending in ``…`` if truncated.
    """
    if len(text) <= length:
        return text
    return text[:length].rsplit(" ", 1)[0] + "…"


# --------------------------------------------------------------------------- #
# Default loader
# --------------------------------------------------------------------------- #
def load_default_corpus() -> AttackCorpus:
    """Build the default :class:`AttackCorpus`.

    If ``config/attack_descriptions.yaml`` exists it is merged over the
    in-code defaults, so teams can add per-deployment notes without
    touching code.

    Returns:
        A ready-to-use :class:`AttackCorpus`.
    """
    descriptions = dict(_DEFAULT_DESCRIPTIONS)
    if _OVERRIDE_PATH.exists():
        try:
            import yaml

            override = yaml.safe_load(_OVERRIDE_PATH.read_text(encoding="utf-8"))
            if isinstance(override, dict):
                for family, text in override.items():
                    if isinstance(text, str) and text.strip():
                        descriptions[str(family)] = text.strip()
                _LOG.info(
                    "corpus override loaded",
                    extra={"path": rel(_OVERRIDE_PATH), "n_families": len(override)},
                )
        except Exception as exc:  # noqa: BLE001
            _LOG.warning(
                "corpus override failed",
                extra={"path": rel(_OVERRIDE_PATH), "error": str(exc)},
            )
    return AttackCorpus(descriptions=descriptions)


def describe_families() -> dict[str, str]:
    """Return the default family → description mapping.

    Returns:
        Dict copy of :data:`_DEFAULT_DESCRIPTIONS`.
    """
    return dict(_DEFAULT_DESCRIPTIONS)


def list_families() -> list[str]:
    """Return the sorted list of default families.

    Returns:
        Sorted family ids.
    """
    return sorted(_DEFAULT_DESCRIPTIONS.keys())