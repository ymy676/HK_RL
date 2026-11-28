"""State acquisition, parsing, validation and canonicalisation.

Pipeline (each stage is a separate component, per the phase contract):

1. :mod:`hk_rl_env.state.reader`   -- byte-offset incremental JSONL reading.
2. :mod:`hk_rl_env.state.parser`   -- JSON decoding and per-record extraction.
3. :mod:`hk_rl_env.state.validate` -- type checking and canonicalisation.
4. :mod:`hk_rl_env.state.sources`  -- live / replay / mock state sources.
5. :mod:`hk_rl_env.observation`    -- observation construction (separate package).
"""

from __future__ import annotations

from .reader import JsonlStateReader, ReaderStats
from .schema import (
    BossState,
    CanonicalState,
    Issue,
    PlayerState,
    ReaderHealth,
    Severity,
    StateEnvelope,
    TerrainState,
    ThreatState,
)
from .sources import (
    JsonlFileStateSource,
    MockStateSource,
    ReplayStateSource,
    StateSource,
    StateSourceError,
)

__all__ = [
    "JsonlStateReader",
    "ReaderStats",
    "CanonicalState",
    "PlayerState",
    "BossState",
    "ThreatState",
    "TerrainState",
    "StateEnvelope",
    "ReaderHealth",
    "Issue",
    "Severity",
    "StateSource",
    "StateSourceError",
    "JsonlFileStateSource",
    "ReplayStateSource",
    "MockStateSource",
]
