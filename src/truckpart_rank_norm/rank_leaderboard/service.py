"""Deterministic, depot-diversified leaderboard built from masked ranking slots."""

from __future__ import annotations

import hashlib
import math
from typing import Mapping, Sequence

from truckpart_rank_norm.oem_pad_masker.contracts import MaskedFeatureRecord

from .contracts import (
    LeaderboardConfig,
    LeaderboardEntry,
    LeaderboardResult,
    RankingParityError,
)


def _stable_sigmoid(value: float, clamp: float = 40.0) -> float:
    if not math.isfinite(value):
        return 0.5
    bounded = max(-clamp, min(clamp, float(value)))
    if bounded >= 0.0:
        return 1.0 / (1.0 + math.exp(-bounded))
    exp_pos = math.exp(bounded)
    return exp_pos / (1.0 + exp_pos)


class RankLeaderboardService:
    """Ranks exposure slots deterministically while immunizing the main board against depot flooding.

    Protection strength is derived from each depot's sample sufficiency: depots
    with few active samples are allowed a loose share cap (preserving the long
    tail), while mature depots are held to the configured strict cap.  Because
    flooding the main board requires many entries, a flooding depot necessarily
    has high sufficiency and therefore receives the strict cap.
    """

    def __init__(self, config: LeaderboardConfig | None = None) -> None:
        self.config = config or LeaderboardConfig()
        self.config.validate()

    @staticmethod
    def sample_sufficiency(active_count: int, reference: int) -> float:
        if reference <= 0:
            return 1.0
        return max(0.0, min(1.0, active_count / float(reference)))

    def _raw_entries(
        self,
        records: Sequence[MaskedFeatureRecord],
        weights: Sequence[float],
        damping_by_depot: Mapping[str, float],
    ) -> tuple[LeaderboardEntry, ...]:
        """Compute score-only entries with no cap, independent of segmentation."""
        entries: list[LeaderboardEntry] = []
        for rec in sorted(records, key=lambda item: item.canonical_key()):
            if rec.is_masked or rec.mask_weight <= 0.0:
                continue
            if len(rec.scaled_features) != len(weights):
                raise RankingParityError("weights and scaled feature dimension mismatch")
            base = sum(float(w) * float(x) for w, x in zip(weights, rec.scaled_features))
            base *= float(rec.mask_weight)
            damping = float(damping_by_depot.get(rec.depot_id, 1.0))
            if not math.isfinite(damping) or damping <= 0.0:
                damping = 1.0
            prob = _stable_sigmoid(base)
            entries.append(
                LeaderboardEntry(
                    rank=0,
                    depot_id=rec.depot_id,
                    query_id=rec.query_id,
                    slot_idx=rec.slot_idx,
                    sku_code=rec.sku_code,
                    is_masked=False,
                    mask_reason=rec.mask_reason,
                    click_prob=prob,
                    base_score=base,
                    depot_damping=damping,
                    share_penalty=0.0,
                    rank_score=prob * damping,
                )
            )
        return tuple(entries)

    def _apply_cap(
        self,
        raw_entries: Sequence[LeaderboardEntry],
        reference_samples: int,
    ) -> tuple[tuple[LeaderboardEntry, ...], tuple[str, ...]]:
        """Demote excess entries of over-concentrated depots in a deterministic pass."""
        n = len(raw_entries)
        if n == 0:
            return (), ()

        counts: dict[str, int] = {}
        for entry in raw_entries:
            counts[entry.depot_id] = counts.get(entry.depot_id, 0) + 1

        enforce = n >= self.config.min_batch_for_cap
        quotas: dict[str, int] = {}
        for depot, count in counts.items():
            if not enforce:
                quotas[depot] = count
                continue
            sufficiency = self.sample_sufficiency(count, reference_samples)
            effective_cap = self.config.max_depot_share + (
                1.0 - self.config.max_depot_share
            ) * (1.0 - sufficiency)
            quotas[depot] = max(1, int(math.floor(effective_cap * n)))

        ordered = sorted(raw_entries, key=lambda e: (-e.rank_score, e.canonical_key()))
        selected: list[LeaderboardEntry] = []
        deferred: list[LeaderboardEntry] = []
        used: dict[str, int] = {}
        capped: set[str] = set()
        for entry in ordered:
            depot_used = used.get(entry.depot_id, 0)
            if depot_used < quotas[entry.depot_id]:
                selected.append(entry)
                used[entry.depot_id] = depot_used + 1
            else:
                capped.add(entry.depot_id)
                penalty = self.config.share_penalty_scale * (
                    (depot_used + 1 - quotas[entry.depot_id]) / max(1, quotas[entry.depot_id])
                )
                deferred.append(
                    LeaderboardEntry(
                        rank=0,
                        depot_id=entry.depot_id,
                        query_id=entry.query_id,
                        slot_idx=entry.slot_idx,
                        sku_code=entry.sku_code,
                        is_masked=entry.is_masked,
                        mask_reason=entry.mask_reason,
                        click_prob=entry.click_prob,
                        base_score=entry.base_score,
                        depot_damping=entry.depot_damping,
                        share_penalty=penalty,
                        rank_score=entry.rank_score,
                    )
                )

        placement = selected + deferred
        ranked = tuple(
            LeaderboardEntry(
                rank=idx + 1,
                depot_id=e.depot_id,
                query_id=e.query_id,
                slot_idx=e.slot_idx,
                sku_code=e.sku_code,
                is_masked=e.is_masked,
                mask_reason=e.mask_reason,
                click_prob=e.click_prob,
                base_score=e.base_score,
                depot_damping=e.depot_damping,
                share_penalty=e.share_penalty,
                rank_score=e.rank_score,
            )
            for idx, e in enumerate(placement)
        )
        return ranked, tuple(sorted(capped))

    @staticmethod
    def _digest(entries: Sequence[LeaderboardEntry]) -> str:
        hasher = hashlib.sha256()
        for entry in entries:
            payload = (
                f"{entry.rank}|{entry.depot_id}|{entry.query_id}|{entry.slot_idx}|"
                f"{entry.sku_code}|{entry.rank_score:.15g}|{entry.share_penalty:.15g}"
            )
            hasher.update(payload.encode("utf-8"))
        return hasher.hexdigest()[:16]

    def _finalize(
        self,
        ranked_raw: Sequence[LeaderboardEntry],
        records: Sequence[MaskedFeatureRecord],
        reference_samples: int,
    ) -> LeaderboardResult:
        ranked, capped = self._apply_cap(ranked_raw, reference_samples)
        counts: dict[str, int] = {}
        for entry in ranked:
            counts[entry.depot_id] = counts.get(entry.depot_id, 0) + 1
        masked_count = sum(1 for rec in records if rec.is_masked or rec.mask_weight <= 0.0)
        return LeaderboardResult(
            entries=ranked,
            leaderboard_digest=self._digest(ranked),
            depot_entry_counts=dict(sorted(counts.items())),
            active_count=len(ranked_raw),
            masked_count=masked_count,
            parity_ok=True,
            parity_max_diff=0.0,
            capped_depots=capped,
        )

    def build(
        self,
        records: Sequence[MaskedFeatureRecord],
        weights: Sequence[float],
        damping_by_depot: Mapping[str, float] | None = None,
        reference_samples: int = 8,
    ) -> LeaderboardResult:
        """Build the canonical leaderboard for a complete, already-deduplicated exposure set."""
        raw_entries = self._raw_entries(records, weights, damping_by_depot or {})
        return self._finalize(raw_entries, records, reference_samples)

    def build_segmented(
        self,
        records: Sequence[MaskedFeatureRecord],
        weights: Sequence[float],
        segment_size: int,
        damping_by_depot: Mapping[str, float] | None = None,
        reference_samples: int = 8,
    ) -> LeaderboardResult:
        """Build the same leaderboard from independently scored segments.

        Each segment contributes score-only entries; the concentration cap is
        applied once over the union, so segmentation cannot alter final ranks.
        """
        if segment_size <= 0:
            raise RankingParityError("segment_size must be positive")
        ordered = sorted(records, key=lambda item: item.canonical_key())
        segmented_raw: list[LeaderboardEntry] = []
        for start in range(0, len(ordered), segment_size):
            segmented_raw.extend(
                self._raw_entries(
                    ordered[start : start + segment_size],
                    weights,
                    damping_by_depot or {},
                )
            )
        return self._finalize(segmented_raw, records, reference_samples)

    @staticmethod
    def parity_diff(
        lhs: LeaderboardResult,
        rhs: LeaderboardResult,
    ) -> float:
        """Maximum score difference across parallel entries, used as a parity guard."""
        if lhs.leaderboard_digest == rhs.leaderboard_digest:
            return 0.0
        left = {e.canonical_key(): e for e in lhs.entries}
        right = {e.canonical_key(): e for e in rhs.entries}
        if set(left) != set(right):
            return float("inf")
        return max(
            abs(left[key].rank_score - right[key].rank_score) for key in left
        )

    def build_verified(
        self,
        records: Sequence[MaskedFeatureRecord],
        weights: Sequence[float],
        segment_size: int,
        damping_by_depot: Mapping[str, float] | None = None,
        reference_samples: int = 8,
    ) -> LeaderboardResult:
        """Full and segmented runs must agree; otherwise no scores are emitted."""
        full = self.build(records, weights, damping_by_depot, reference_samples)
        segmented = self.build_segmented(
            records, weights, segment_size, damping_by_depot, reference_samples
        )
        diff = self.parity_diff(full, segmented)
        if full.leaderboard_digest != segmented.leaderboard_digest or diff > self.config.rank_parity_tolerance:
            raise RankingParityError(
                f"full={full.leaderboard_digest} segmented={segmented.leaderboard_digest} max_diff={diff}"
            )
        return full

