"""Multi-mode equivalence verifier and streaming tracemalloc linearity probe."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression, DepotSkuIngestService, IngestBatchConfig
from truckpart_rank_norm.oem_pad_masker import OemPadMaskerService
from truckpart_rank_norm.rank_weight_accum import RankWeightAccumService, WeightStateSnapshot
from truckpart_rank_norm.spare_norm_reducer import NormStatsSnapshot, SpareNormReducerService

from .contracts import (
    MemoryLinearityPoint,
    MemoryLinearityReport,
    ParityCheckResult,
    ParityProbeConfig,
)

DEPOT_POOL: tuple[str, ...] = ("CN-JN-01", "CN-WH-02", "CN-CD-03", "CN-SY-04")
SKU_POOL: tuple[str, ...] = (
    "WG9725470001",
    "AZ9725520276",
    "612600081334",
    "DZ9114160030",
    "199014320055",
    "VG1560070012",
)


class SkuParityProbeService:
    """Verifies cross-mode alignment and O(N) memory scaling."""

    def __init__(
        self,
        config: ParityProbeConfig | None = None,
        ingest_service: DepotSkuIngestService | None = None,
        masker_service: OemPadMaskerService | None = None,
        reducer_service: SpareNormReducerService | None = None,
        accum_service: RankWeightAccumService | None = None,
    ) -> None:
        self.config = config or ParityProbeConfig()
        self.config.validate()
        self.ingest = ingest_service or DepotSkuIngestService(IngestBatchConfig(future_policy="quarantine"))
        self.masker = masker_service or OemPadMaskerService()
        self.reducer = reducer_service or SpareNormReducerService()
        self.accum = accum_service or RankWeightAccumService()

    def generate_synthetic_impressions(
        self,
        count: int,
        seed: int = 202611,
        norm_version: int = 1,
        large_offset: float = 0.0,
        padding_every: int = 7,
    ) -> tuple[DepotSearchImpression, ...]:
        """Synthesize deterministic heavy-duty truck spare-part search impressions."""
        rng = random.Random(seed)
        records: list[DepotSearchImpression] = []
        base_ts = 1759990000
        for idx in range(count):
            depot_id = DEPOT_POOL[idx % len(DEPOT_POOL)]
            query_id = f"Q{idx // 4:05d}"
            slot_idx = idx % 4
            is_pad = padding_every > 0 and (idx % padding_every == padding_every - 1)
            sku_code = "PAD_SLOT" if is_pad else SKU_POOL[(idx + rng.randint(0, 5)) % len(SKU_POOL)]
            stock_qty = 0 if is_pad else rng.randint(1, 80)
            clicked = 0 if is_pad else (1 if rng.random() < 0.28 else 0)
            feats = (
                round(0.45 + 0.5 * rng.random(), 6) + large_offset,
                round(4.0 + 68.0 * rng.random(), 6),
                round(0.3 + 0.7 * rng.random(), 6),
                round(1.0 + 4.5 * rng.random(), 6),
                round(5.2 + 3.8 * rng.random(), 6),
            )
            records.append(
                DepotSearchImpression(
                    depot_id=depot_id,
                    query_id=query_id,
                    slot_idx=slot_idx,
                    sku_code=sku_code,
                    stock_qty=stock_qty,
                    is_padding=is_pad,
                    query_ts=base_ts + idx,
                    clicked=clicked,
                    features=feats,
                    norm_version=norm_version,
                )
            )
        return tuple(records)

    def _run_slice_mode(
        self,
        impressions: Sequence[DepotSearchImpression],
        slice_size: int,
        initial_weights: WeightStateSnapshot,
    ) -> tuple[NormStatsSnapshot, WeightStateSnapshot]:
        report = self.ingest.ingest(impressions, batch_size=slice_size)
        shards = []
        for slc in report.slices:
            masked = self.masker.mask_and_scale_batch(slc.records)
            shards.append(
                self.reducer.build_shard(
                    shard_id=f"slice-{slc.slice_index:04d}",
                    depot_id="MIXED",
                    records=masked.records,
                    norm_version=initial_weights.norm_version,
                )
            )
        stats = self.reducer.merge_shards(shards, norm_version=initial_weights.norm_version)
        deltas = []
        for slc in report.slices:
            scaled = self.masker.mask_and_scale_batch(
                slc.records, means=stats.means, variances=stats.variances
            )
            deltas.append(
                self.accum.accumulate_shard_delta(
                    delta_id=f"delta-{slc.slice_index:04d}",
                    depot_id="MIXED",
                    records=scaled.records,
                    state=initial_weights,
                )
            )
        updated_weights = self.accum.apply_gradient_step(initial_weights, deltas)
        return stats, updated_weights

    def _run_shuffled_depot_mode(
        self,
        impressions: Sequence[DepotSearchImpression],
        initial_weights: WeightStateSnapshot,
    ) -> tuple[NormStatsSnapshot, WeightStateSnapshot]:
        shuffled = list(impressions)
        random.Random(self.config.shuffle_seed).shuffle(shuffled)
        report = self.ingest.ingest(shuffled, batch_size=max(1, len(shuffled)))
        by_depot = self.ingest.split_by_depot(report.accepted_records)
        shards = []
        for depot_id, recs in by_depot.items():
            masked = self.masker.mask_and_scale_batch(recs)
            shards.append(
                self.reducer.build_shard(
                    shard_id=f"depot-{depot_id}",
                    depot_id=depot_id,
                    records=masked.records,
                    norm_version=initial_weights.norm_version,
                )
            )
        # Reverse shard list intentionally before merge to verify permutation invariance.
        stats = self.reducer.merge_shards(list(reversed(shards)), norm_version=initial_weights.norm_version)
        deltas = []
        for depot_id, recs in reversed(list(by_depot.items())):
            scaled = self.masker.mask_and_scale_batch(
                recs, means=stats.means, variances=stats.variances
            )
            deltas.append(
                self.accum.accumulate_shard_delta(
                    delta_id=f"delta-{depot_id}",
                    depot_id=depot_id,
                    records=scaled.records,
                    state=initial_weights,
                )
            )
        updated_weights = self.accum.apply_gradient_step(initial_weights, deltas)
        return stats, updated_weights

    @staticmethod
    def _max_abs_diff(lhs: Sequence[float], rhs: Sequence[float]) -> float:
        if not lhs and not rhs:
            return 0.0
        return max(abs(float(a) - float(b)) for a, b in zip(lhs, rhs))

    def verify_execution_parity(
        self,
        impressions: Sequence[DepotSearchImpression],
        micro_batch_size: int | None = None,
    ) -> ParityCheckResult:
        """Verify strict alignment across full, micro-batch, single-item, and shuffled depot runs."""
        if not impressions:
            raise ValueError("impressions must be non-empty")
        ver = impressions[0].norm_version
        init_w = self.accum.initial_state(norm_version=ver)
        mb_size = micro_batch_size or self.config.micro_batch_size

        full_stats, full_w = self._run_slice_mode(impressions, len(impressions), init_w)
        micro_stats, micro_w = self._run_slice_mode(impressions, mb_size, init_w)
        single_stats, single_w = self._run_slice_mode(impressions, 1, init_w)
        depot_stats, depot_w = self._run_shuffled_depot_mode(impressions, init_w)

        candidates = (
            (micro_stats, micro_w),
            (single_stats, single_w),
            (depot_stats, depot_w),
        )
        max_mean = max(self._max_abs_diff(full_stats.means, s.means) for s, _ in candidates)
        max_var = max(self._max_abs_diff(full_stats.variances, s.variances) for s, _ in candidates)
        max_weight = max(self._max_abs_diff(full_w.weights, w.weights) for _, w in candidates)

        # Verify late-shard retraction drift across depots.
        by_depot = self.ingest.split_by_depot(self.ingest.ingest(impressions).accepted_records)
        retraction_drift = 0.0
        if len(by_depot) >= 2:
            depot_names = sorted(by_depot)
            drop_depot = depot_names[-1]
            shards = [
                self.reducer.build_shard(
                    shard_id=f"retract-test-{d}",
                    depot_id=d,
                    records=self.masker.mask_and_scale_batch(recs).records,
                    norm_version=ver,
                )
                for d, recs in by_depot.items()
            ]
            merged_all = self.reducer.merge_shards(shards, norm_version=ver)
            retracted = self.reducer.retract_shard(merged_all, shards[-1])
            merged_without = self.reducer.merge_shards(shards[:-1], norm_version=ver)
            retraction_drift = max(
                self._max_abs_diff(retracted.means, merged_without.means),
                self._max_abs_diff(retracted.variances, merged_without.variances),
            )

        tol = self.config.parity_tolerance
        passed = (
            max_mean <= tol
            and max_var <= tol
            and max_weight <= tol
            and retraction_drift <= tol
        )
        return ParityCheckResult(
            passed=passed,
            total_records=len(impressions),
            active_records=full_stats.valid_count,
            padded_records=full_stats.padded_count,
            max_mean_diff=max_mean,
            max_variance_diff=max_var,
            max_weight_diff=max_weight,
            retraction_drift=retraction_drift,
            full_batch_digest=full_w.state_digest,
            micro_batch_digest=micro_w.state_digest,
            single_item_digest=single_w.state_digest,
            shuffled_depot_digest=depot_w.state_digest,
        )

    def measure_memory_linearity(
        self,
        scale_points: Sequence[int] = (120, 360, 720),
        chunk_size: int = 24,
    ) -> MemoryLinearityReport:
        """Profile streaming micro-batch memory peak across increasing item counts."""
        points: list[MemoryLinearityPoint] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()

        try:
            for count in scale_points:
                tracemalloc.reset_peak()
                t0 = time.perf_counter()
                snapshot = self.reducer.empty_snapshot(norm_version=1)
                state = self.accum.initial_state(norm_version=1)
                for start in range(0, count, chunk_size):
                    batch_n = min(chunk_size, count - start)
                    chunk = self.generate_synthetic_impressions(batch_n, seed=100 + start)
                    masked = self.masker.mask_and_scale_batch(chunk)
                    shard = self.reducer.build_shard(
                        shard_id=f"stream-{start}",
                        depot_id="STREAM",
                        records=masked.records,
                        norm_version=1,
                    )
                    snapshot = self.reducer.merge_shards([shard], base=snapshot, norm_version=1)
                    scaled = self.masker.mask_and_scale_batch(
                        chunk, means=snapshot.means, variances=snapshot.variances
                    )
                    delta = self.accum.accumulate_shard_delta(
                        delta_id=f"d-{start}",
                        depot_id="STREAM",
                        records=scaled.records,
                        state=state,
                    )
                    state = self.accum.apply_gradient_step(state, [delta])

                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                current_b, peak_b = tracemalloc.get_traced_memory()
                points.append(
                    MemoryLinearityPoint(
                        item_count=count,
                        peak_bytes=peak_b,
                        current_bytes=current_b,
                        elapsed_ms=round(elapsed_ms, 3),
                        bytes_per_item=round(peak_b / max(1, count), 2),
                    )
                )
        finally:
            if not was_tracing:
                tracemalloc.stop()

        max_bpi = max(p.bytes_per_item for p in points) if points else 0.0
        if len(points) >= 2 and points[0].peak_bytes > 0:
            scale_ratio = points[-1].item_count / max(1, points[0].item_count)
            mem_ratio = points[-1].peak_bytes / max(1, points[0].peak_bytes)
            slope_ratio = round(mem_ratio / max(1.0, scale_ratio), 4)
        else:
            slope_ratio = 1.0
        passed = max_bpi <= self.config.max_bytes_per_item and slope_ratio <= 2.5
        return MemoryLinearityReport(
            passed=passed,
            points=tuple(points),
            growth_slope_ratio=slope_ratio,
            max_bytes_per_item=round(max_bpi, 2),
        )
