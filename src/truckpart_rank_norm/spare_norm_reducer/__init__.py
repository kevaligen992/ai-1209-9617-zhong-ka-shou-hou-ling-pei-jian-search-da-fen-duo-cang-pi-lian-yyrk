"""Cross-depot deterministic normalization statistics reduction and shard retraction."""

from .contracts import (
    DepotStatShard,
    NormStatsSnapshot,
    ReducerConfig,
    ReducerError,
)
from .service import SpareNormReducerService

__all__ = [
    "DepotStatShard",
    "NormStatsSnapshot",
    "ReducerConfig",
    "ReducerError",
    "SpareNormReducerService",
]
