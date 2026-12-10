"""Data contracts for SQLite WAL rule checkpoints, optimistic locks, and rollbacks."""

from __future__ import annotations

from dataclasses import dataclass

from truckpart_rank_norm.rank_weight_accum.contracts import WeightStateSnapshot
from truckpart_rank_norm.spare_norm_reducer.contracts import NormStatsSnapshot


class LedgerError(RuntimeError):
    """Base error for ranking-normalization ledger operations."""


class OptimisticLockConflict(LedgerError):
    """Raised when expected_lock_rev does not match the persisted ledger revision."""

    def __init__(self, expected_rev: int, actual_rev: int) -> None:
        self.expected_rev = expected_rev
        self.actual_rev = actual_rev
        super().__init__(
            f"optimistic lock conflict: expected_lock_rev={expected_rev}, actual_lock_rev={actual_rev}"
        )


class IdempotencyConflictError(LedgerError):
    """Raised when an idempotency key is reused with a different request payload."""

    def __init__(self, idempotency_key: str) -> None:
        self.idempotency_key = idempotency_key
        super().__init__(f"idempotency key {idempotency_key!r} reused with mismatched payload")


@dataclass(frozen=True)
class NormRuleEntry:
    """Persisted ranking normalization rule and weight checkpoint."""

    norm_version: int
    lock_rev: int
    active: bool
    is_rolled_back: bool
    stats: NormStatsSnapshot
    weights: WeightStateSnapshot
    created_at: float
    note: str
    protection_basis: tuple[dict[str, object], ...] = ()


@dataclass(frozen=True)
class LedgerCommitResult:
    """Result returned by a committed or replayed ledger mutation."""

    rule: NormRuleEntry
    new_lock_rev: int
    replayed: bool
    committed_shard_ids: tuple[str, ...]
    retracted_shard_id: str | None = None
    batch_digest: str | None = None
    skipped: bool = False
    skip_reason: str | None = None


@dataclass(frozen=True)
class RollbackResult:
    """Outcome of rolling back to a historical norm_version checkpoint."""

    restored_rule: NormRuleEntry
    new_lock_rev: int
    invalidated_versions: tuple[int, ...]
    fenced_shard_ids: tuple[str, ...]
    replayed: bool = False
