# FILE: src/nlp/flowlang.py
"""FlowLang serialiser — turns each flow row into a token string.

FlowLang is the compact, quantile-bucketed text representation of a flow
that feeds the NLP classifier. It maps every selected numeric feature into
a symbolic token (e.g. ``dur_hi``, ``fwd_pkts_mid``, ``syn_2``) so that:

* tokens generalise across raw magnitudes (quantile bucketing),
* tokens are interpretable (the n-gram explainer renders them as-is),
* the string is compact (dozens of tokens per flow, not ~80 float columns).

The bucketing boundaries are *fitted* on training data (see
:meth:`FlowLang.fit`) and persisted so that inference-time serialisation is
identical. Bucketing is deterministic given the fitted boundaries.

Token grammar (stable across releases):

    <field>_<bucket>            e.g. dur_hi, total_bytes_mid
    <field>_flag_<name>         e.g. flags_rst_1
    proto_<tcp|udp|icmp|other>

Feature-name aliases: this module uses short, human-readable field names
(``dur``, ``fwd_pkts``, etc.) derived from the canonical columns via a
small fixed map so that the tokens remain readable.

Synopsis objective served: §4.5 NLP (FlowLang serialiser);
explain_ngrams (§4.9) renders tokens directly.

Side effects: none (pure transform). Fitted boundaries are stored in the
:class:`FlowLang` instance for reuse.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from src.utils.logger import get_logger
from src.utils.validate import FeatureError

_LOG = get_logger("nlp.flowlang")

# Fixed bucket labels (5 buckets, mapped to short symbols).
_BUCKET_LABELS: tuple[str, ...] = ("vl", "lo", "mid", "hi", "vh")

# Canonical column -> short field name used in tokens. Unknown columns
# fall back to a cleaned version of the canonical name.
_SHORT_NAMES: dict[str, str] = {
    "flow_duration": "dur",
    "tot_fwd_pkts": "fwd_pkts",
    "tot_bwd_pkts": "bwd_pkts",
    "totlen_fwd_pkts": "fwd_bytes",
    "totlen_bwd_pkts": "bwd_bytes",
    "bytes_per_second": "bps",
    "packets_per_second": "pps",
    "bytes_per_packet_fwd": "bpp_fwd",
    "bytes_per_packet_bwd": "bpp_bwd",
    "fwd_packet_ratio": "fwd_pkt_ratio",
    "fwd_byte_ratio": "fwd_byte_ratio",
    "syn_ack_ratio": "syn_ack_ratio",
    "rst_flag_ratio": "rst_flag_ratio",
    "total_flags": "total_flags",
    "total_bytes": "total_bytes",
    "total_packets": "total_packets",
    "dst_port": "port",
    "log_flow_duration": "log_dur",
    "log_total_bytes": "log_total_bytes",
    "idle_active_ratio": "idle_active",
    "protocol": "proto",
}

# Protocol mapping. Matches CICFlowMeter's numeric codes.
_PROTOCOL_MAP: dict[int, str] = {0: "other", 1: "icmp", 6: "tcp", 17: "udp"}


# --------------------------------------------------------------------------- #
# Config / result
# --------------------------------------------------------------------------- #
@dataclass
class FlowLangConfig:
    """Configuration for the FlowLang serialiser.

    Attributes:
        numeric_features: Canonical numeric columns serialised as bucketed
            tokens.
        flag_features: Binary/flag columns serialised as
            ``<field>_flag_<name>_<0|1>``.
        protocol_column: Optional column holding the numeric protocol id;
            when present, serialised as ``proto_<name>``.
        n_buckets: Number of quantile buckets per numeric feature.
    """

    numeric_features: list[str] = field(default_factory=list)
    flag_features: list[str] = field(default_factory=list)
    protocol_column: str = "protocol"
    n_buckets: int = 5


@dataclass
class FlowLangFit:
    """Fitted quantile boundaries for a FlowLang serialiser.

    Attributes:
        boundaries: Mapping ``feature -> sorted list of quantile boundaries``
            (length ``n_buckets - 1``). Values are ``float32``.
        features_seen: Ordered list of numeric features used at fit time.
        n_fit_rows: Number of rows the boundaries were fitted on.
    """

    boundaries: dict[str, list[float]] = field(default_factory=dict)
    features_seen: list[str] = field(default_factory=list)
    n_fit_rows: int = 0


# --------------------------------------------------------------------------- #
# Serialiser
# --------------------------------------------------------------------------- #
class FlowLang:
    """Serialise flow rows to token strings.

    Attributes:
        config: :class:`FlowLangConfig` describing which columns to
            serialise.
        fit: Fitted :class:`FlowLangFit` (or ``None`` until :meth:`fit` is
            called).
    """

    def __init__(self, config: FlowLangConfig | None = None) -> None:
        self.config: FlowLangConfig = config or FlowLangConfig()
        self._fit: FlowLangFit | None = None

    # ------------------------------------------------------------------ #
    # fit
    # ------------------------------------------------------------------ #
    def fit(self, df: pd.DataFrame) -> "FlowLang":
        """Fit quantile boundaries for every numeric feature.

        Args:
            df: Training frame. Must contain the columns listed in
                :attr:`config.numeric_features`.

        Returns:
            ``self`` (fitted).

        Raises:
            FeatureError: If ``df`` is empty or no numeric feature is
                available.
        """
        if df.empty:
            raise FeatureError("cannot fit FlowLang on an empty frame")
        features = [
            f for f in self.config.numeric_features
            if f in df.columns and np.issubdtype(df[f].dtype, np.number)
        ]
        if not features:
            raise FeatureError(
                "no configured numeric feature present in DataFrame"
            )
        n_buckets = max(2, int(self.config.n_buckets))
        quantiles = np.linspace(0.0, 1.0, n_buckets + 1)[1:-1]
        boundaries: dict[str, list[float]] = {}
        for feature in features:
            values = df[feature].replace([np.inf, -np.inf], np.nan).dropna()
            if values.empty:
                boundaries[feature] = []
                continue
            try:
                qs = np.quantile(values.to_numpy(dtype="float64"), quantiles)
            except Exception:  # noqa: BLE001
                qs = np.array([], dtype="float64")
            # De-duplicate boundaries that collapse on near-constant features.
            unique = sorted({float(q) for q in qs if np.isfinite(q)})
            boundaries[feature] = unique
        self._fit = FlowLangFit(
            boundaries=boundaries,
            features_seen=features,
            n_fit_rows=int(len(df)),
        )
        _LOG.info(
            "flowlang fitted",
            extra={"n_features": len(features), "n_rows": len(df)},
        )
        return self

    # ------------------------------------------------------------------ #
    # transform
    # ------------------------------------------------------------------ #
    def _bucket(self, feature: str, value: float) -> str:
        """Map a single value into the bucket label.

        Args:
            feature: Canonical feature name.
            value: Raw value.

        Returns:
            One of the bucket labels, or ``"na"`` for missing.
        """
        if self._fit is None:
            raise FeatureError("FlowLang is not fitted")
        boundaries = self._fit.boundaries.get(feature, [])
        if not np.isfinite(value):
            return "na"
        idx = 0
        for boundary in boundaries:
            if value > boundary:
                idx += 1
            else:
                break
        # idx in [0, len(boundaries)]
        idx = min(idx, len(_BUCKET_LABELS) - 1)
        return _BUCKET_LABELS[idx]

    def transform_one(self, row: Mapping[str, object]) -> str:
        """Serialise a single row.

        Args:
            row: Mapping of canonical column names to values.

        Returns:
            A space-separated token string, e.g.
            ``"dur_hi fwd_pkts_mid proto_tcp flags_rst_0 ..."``.

        Raises:
            FeatureError: If the serialiser is not fitted.
        """
        if self._fit is None:
            raise FeatureError("FlowLang is not fitted")
        tokens: list[str] = []

        # 1. Protocol.
        proto_col = self.config.protocol_column
        if proto_col in row:
            raw_proto = row.get(proto_col)
            try:
                code = int(float(raw_proto)) if raw_proto is not None else 0
            except (TypeError, ValueError):
                code = 0
            proto = _PROTOCOL_MAP.get(code, "other")
            tokens.append(f"proto_{proto}")

        # 2. Numeric buckets.
        for feature in self._fit.features_seen:
            raw = row.get(feature)
            try:
                value = float(raw) if raw is not None else float("nan")
            except (TypeError, ValueError):
                value = float("nan")
            short = _SHORT_NAMES.get(feature, feature)
            bucket = self._bucket(feature, value)
            tokens.append(f"{short}_{bucket}")

        # 3. Flag features.
        for feature in self.config.flag_features:
            raw = row.get(feature)
            if raw is None:
                continue
            try:
                value = float(raw)
            except (TypeError, ValueError):
                continue
            short = _SHORT_NAMES.get(feature, feature)
            tokens.append(f"{short}_flag_{int(value > 0)}")

        return " ".join(tokens)

    def transform(self, df: pd.DataFrame,
                  max_rows: int | None = None) -> list[str]:
        """Serialise each row in ``df`` to a token string.

        Args:
            df: Frame with the configured feature columns.
            max_rows: Optional cap on rows to serialise.

        Returns:
            List of token strings, one per row.

        Raises:
            FeatureError: If the serialiser is not fitted.
        """
        if self._fit is None:
            raise FeatureError("FlowLang is not fitted")
        working = df if max_rows is None else df.head(max_rows)
        tokenised: list[str] = []
        for record in working.to_dict(orient="records"):
            tokenised.append(self.transform_one(record))
        return tokenised

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def to_state(self) -> dict:
        """Return a JSON-serialisable snapshot of the fitted state.

        Returns:
            Dict with ``config`` and ``fit`` sub-dicts.
        """
        return {
            "config": {
                "numeric_features": list(self.config.numeric_features),
                "flag_features": list(self.config.flag_features),
                "protocol_column": self.config.protocol_column,
                "n_buckets": int(self.config.n_buckets),
            },
            "fit": (
                {
                    "boundaries": {k: list(v) for k, v in self._fit.boundaries.items()},
                    "features_seen": list(self._fit.features_seen),
                    "n_fit_rows": int(self._fit.n_fit_rows),
                }
                if self._fit is not None
                else None
            ),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, object]) -> "FlowLang":
        """Reconstruct a fitted FlowLang from a saved state.

        Args:
            state: Dict produced by :meth:`to_state`.

        Returns:
            A fitted :class:`FlowLang`.

        Raises:
            FeatureError: If the state is malformed.
        """
        try:
            config_raw = state.get("config") or {}
            fit_raw = state.get("fit") or {}
            config = FlowLangConfig(
                numeric_features=list(config_raw.get("numeric_features", [])),
                flag_features=list(config_raw.get("flag_features", [])),
                protocol_column=str(config_raw.get("protocol_column", "protocol")),
                n_buckets=int(config_raw.get("n_buckets", 5)),
            )
            instance = cls(config=config)
            boundaries_raw = fit_raw.get("boundaries", {}) or {}
            boundaries = {
                str(k): [float(x) for x in v]
                for k, v in boundaries_raw.items()
            }
            instance._fit = FlowLangFit(
                boundaries=boundaries,
                features_seen=list(fit_raw.get("features_seen", [])),
                n_fit_rows=int(fit_raw.get("n_fit_rows", 0)),
            )
        except (TypeError, ValueError) as exc:
            raise FeatureError(f"invalid FlowLang state: {exc}") from exc
        return instance


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def default_config(feature_columns: Iterable[str],
                   protocol_column: str = "protocol",
                   n_buckets: int = 5) -> FlowLangConfig:
    """Build a reasonable default :class:`FlowLangConfig`.

    Args:
        feature_columns: Canonical numeric columns to serialise.
        protocol_column: Column holding the numeric protocol id.
        n_buckets: Number of quantile buckets per numeric feature.

    Returns:
        A :class:`FlowLangConfig` with all provided numeric columns plus a
        small default set of flag columns (only those present at fit time
        will be serialised).
    """
    flag_candidates = (
        "syn_flag_cnt", "fin_flag_cnt", "rst_flag_cnt",
        "psh_flag_cnt", "ack_flag_cnt", "urg_flag_cnt",
        "ece_flag_cnt", "cwr_flag_cnt",
    )
    features = [c for c in feature_columns if c != protocol_column]
    return FlowLangConfig(
        numeric_features=features,
        flag_features=[c for c in flag_candidates if c in features],
        protocol_column=protocol_column,
        n_buckets=int(n_buckets),
    )


def fit_flowlang(df: pd.DataFrame,
                 numeric_features: Sequence[str],
                 flag_features: Sequence[str] = (),
                 protocol_column: str = "protocol",
                 n_buckets: int = 5) -> FlowLang:
    """Convenience function: build, fit and return a :class:`FlowLang`.

    Args:
        df: Training frame.
        numeric_features: Canonical numeric columns to bucket.
        flag_features: Optional flag/binary columns.
        protocol_column: Column holding the numeric protocol id.
        n_buckets: Number of quantile buckets per numeric feature.

    Returns:
        Fitted :class:`FlowLang`.

    Raises:
        FeatureError: If fitting fails.
    """
    config = FlowLangConfig(
        numeric_features=list(numeric_features),
        flag_features=list(flag_features),
        protocol_column=protocol_column,
        n_buckets=int(n_buckets),
    )
    return FlowLang(config=config).fit(df)