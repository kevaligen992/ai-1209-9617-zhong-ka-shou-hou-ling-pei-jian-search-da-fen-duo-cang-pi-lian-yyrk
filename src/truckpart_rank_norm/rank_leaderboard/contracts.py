"""Data contracts for deterministic, depot-diversified ranking leaderboards."""

from __future__ import annotations

from dataclasses import dataclass, field


class RankingParityError(RuntimeError):
    """Raised when the same exposure set yields different ranks across execution modes.

    When this fires the caller must not emit any scores, otherwise operators would
    observe a leaderboard that changes depending on how the batch was segmented.
    """

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(f"ranking parity violated: {detail}")


@dataclass(frozen=True)
class LeaderboardConfig:
    """Tuning for deterministic ordering and per-depot leaderboard diversity."""

    max_depot_share: float = 0.50
    share_penalty_scale: float = 4.0
    min_batch_for_cap: int = 8
    rank_parity_tolerance: float = 1e-11

    def validate(self) -> None:
        if not (0.0 < self.max_depot_share <= 1.0):
            raise RankingParityError("max_depot_share must be in (0.0, 1.0]")
        if self.share_penalty_scale < 0.0:
            raise RankingParityError("share_penalty_scale must be non-negative")
        if self.min_batch_for_cap < 1:
            raise RankingParityError("min_batch_for_cap must be >= 1")
        if self.rank_parity_tolerance <= 0.0:
            raise RankingParityError("rank_parity_tolerance must be positive")


@dataclass(frozen=True)
class LeaderboardEntry:
    """One ranked search slot with its score provenance."""

    rank: int
    depot_id: str
    query_id: str
    slot_idx: int
    sku_code: str
    is_masked: bool
    mask_reason: str
    click_prob: float
    base_score: float
    depot_damping: float
    share_penalty: float
    rank_score: float

    def canonical_key(self) -> tuple[str, str, int, str]:
        return (self.depot_id, self.query_id, self.slot_idx, self.sku_code)


@dataclass(frozen=True)
class LeaderboardResult:
    """Result of ranking a full exposure set with diversity protection."""

    entries: tuple[LeaderboardEntry, ...]
    leaderboard_digest: str
    depot_entry_counts: dict[str, int] = field(default_factory=dict)
    active_count: int = 0
    masked_count: int = 0
    parity_ok: bool = True
    parity_max_diff: float = 0.0
    capped_depots: tuple[str, ...] = ()
