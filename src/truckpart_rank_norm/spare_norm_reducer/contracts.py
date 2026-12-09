"""Data contracts for cross-warehouse sufficient statistics and shard reduction."""

from __future__ import annotations

from dataclasses import dataclass


class ReducerError(ValueError):
    """Raised when shard reduction or retraction violates invariants."""


@dataclass(frozen=True)
class ReducerConfig:
    """Precision and variance-floor configuration for statistical reduction."""

    feature_dim: int = 5
    decimal_precision: int = 50
    variance_floor: float = 1e-6
    ddof: int = 0

    def validate(self) -> None:
        if self.feature_dim <= 0:
            raise ReducerError("feature_dim must be positive")
        if self.decimal_precision < 28:
            raise ReducerError("decimal_precision must be >= 28")
        if self.variance_floor <= 0.0:
            raise ReducerError("variance_floor must be strictly positive")
        if self.ddof not in (0, 1):
            raise ReducerError("ddof must be 0 or 1")


@dataclass(frozen=True)
class DepotStatShard:
    """Serialized anchor-shifted sufficient statistics for a regional depot shard."""

    shard_id: str
    depot_id: str
    norm_version: int
    valid_count: int
    padded_count: int
    anchor: tuple[str, ...]
    sum_delta: tuple[str, ...]
    sum_sq_delta: tuple[str, ...]
    shard_digest: str

    def is_empty(self) -> bool:
        return self.valid_count == 0


@dataclass(frozen=True)
class NormStatsSnapshot:
    """Global reduced normalization statistics across active depot shards."""

    norm_version: int
    valid_count: int
    padded_count: int
    means: tuple[float, ...]
    variances: tuple[float, ...]
    raw_variances: tuple[float, ...]
    anchor: tuple[str, ...]
    sum_delta: tuple[str, ...]
    sum_sq_delta: tuple[str, ...]
    applied_shard_ids: tuple[str, ...]
    snapshot_digest: str
