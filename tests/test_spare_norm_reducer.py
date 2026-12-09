"""Unit tests for spare_norm_reducer module."""

from __future__ import annotations

import random
import unittest

from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.oem_pad_masker import OemPadMaskerService
from truckpart_rank_norm.spare_norm_reducer import ReducerConfig, ReducerError, SpareNormReducerService


def _masked_records(
    rows: list[tuple[str, str, int, tuple[float, ...], bool]],
    norm_version: int = 1,
):
    masker = OemPadMaskerService()
    imps = [
        DepotSearchImpression(
            depot_id=dep,
            query_id=qid,
            slot_idx=slot,
            sku_code="PAD_SLOT" if pad else f"SKU{slot:03d}",
            stock_qty=0 if pad else 10,
            is_padding=pad,
            query_ts=1759999000,
            clicked=0 if pad else 1,
            features=feats,
            norm_version=norm_version,
        )
        for dep, qid, slot, feats, pad in rows
    ]
    return masker.mask_and_scale_batch(imps).records


class TestSpareNormReducer(unittest.TestCase):
    def test_large_offset_cancellation_protection_retains_exact_variance(self) -> None:
        reducer = SpareNormReducerService(ReducerConfig(variance_floor=1e-12))
        offset = 1e9
        recs = _masked_records(
            [
                ("CN-JN-01", "Q1", 0, (offset + 1.0, 10.0, 0.5, 2.0, 5.0), False),
                ("CN-JN-01", "Q1", 1, (offset + 2.0, 12.0, 0.5, 2.0, 5.0), False),
                ("CN-JN-01", "Q1", 2, (offset + 3.0, 14.0, 0.5, 2.0, 5.0), False),
            ]
        )
        shard = reducer.build_shard("s1", "CN-JN-01", recs, norm_version=1)
        snap = reducer.merge_shards([shard], norm_version=1)
        self.assertAlmostEqual(snap.means[0], offset + 2.0, places=9)
        self.assertAlmostEqual(snap.raw_variances[0], 2.0 / 3.0, places=12)

    def test_permutation_and_shard_split_invariance(self) -> None:
        reducer = SpareNormReducerService()
        raw = [
            ("CN-JN-01", f"Q{i:02d}", i % 4, (0.5 + 0.07 * i, 10.0 + i, 0.4 + 0.03 * i, 1.0 + i, 5.0 + 0.1 * i), i % 5 == 0)
            for i in range(18)
        ]
        recs = list(_masked_records(raw))
        full_shard = reducer.build_shard("full", "ALL", recs, norm_version=1)
        full_snap = reducer.merge_shards([full_shard], norm_version=1)

        rng = random.Random(77)
        shuffled = list(recs)
        rng.shuffle(shuffled)
        split_shards = [
            reducer.build_shard(f"mb-{k}", "MIX", shuffled[k : k + 3], norm_version=1)
            for k in range(0, len(shuffled), 3)
        ]
        rng.shuffle(split_shards)
        split_snap = reducer.merge_shards(split_shards, norm_version=1)

        self.assertEqual(full_snap.valid_count, split_snap.valid_count)
        self.assertEqual(full_snap.padded_count, split_snap.padded_count)
        self.assertEqual(full_snap.means, split_snap.means)
        self.assertEqual(full_snap.variances, split_snap.variances)

    def test_empty_and_all_padded_shards_use_variance_floor(self) -> None:
        reducer = SpareNormReducerService(ReducerConfig(variance_floor=1e-5))
        padded_only = _masked_records(
            [
                ("CN-CD-03", "Q9", 0, (1.0, 2.0, 3.0, 4.0, 5.0), True),
                ("CN-CD-03", "Q9", 1, (9.0, 8.0, 7.0, 6.0, 5.0), True),
            ]
        )
        shard = reducer.build_shard("pad-only", "CN-CD-03", padded_only, norm_version=1)
        snap = reducer.merge_shards([shard], norm_version=1)
        self.assertEqual(snap.valid_count, 0)
        self.assertEqual(snap.padded_count, 2)
        self.assertEqual(snap.variances, (1e-5,) * 5)

    def test_late_shard_retraction_leaves_zero_residual_drift(self) -> None:
        reducer = SpareNormReducerService(ReducerConfig(variance_floor=1e-9))
        s1_recs = _masked_records(
            [
                ("CN-JN-01", "Q1", 0, (1e8 + 1.0, 10.0, 0.5, 2.0, 5.0), False),
                ("CN-JN-01", "Q1", 1, (1e8 + 3.0, 14.0, 0.7, 4.0, 6.0), False),
            ]
        )
        s2_recs = _masked_records(
            [
                ("CN-WH-02", "Q2", 0, (1e8 + 9.0, 30.0, 0.9, 6.0, 8.0), False),
                ("CN-WH-02", "Q2", 1, (999.0, 999.0, 9.0, 9.0, 9.0), True),
            ]
        )
        shard1 = reducer.build_shard("s1", "CN-JN-01", s1_recs, norm_version=1)
        shard2 = reducer.build_shard("s2", "CN-WH-02", s2_recs, norm_version=1)
        merged = reducer.merge_shards([shard1, shard2], norm_version=1)
        retracted = reducer.retract_shard(merged, shard2)
        direct_s1 = reducer.merge_shards([shard1], norm_version=1)

        self.assertEqual(retracted.valid_count, direct_s1.valid_count)
        self.assertEqual(retracted.padded_count, direct_s1.padded_count)
        self.assertEqual(retracted.means, direct_s1.means)
        self.assertEqual(retracted.variances, direct_s1.variances)
        self.assertEqual(retracted.snapshot_digest, direct_s1.snapshot_digest)

    def test_retracting_last_shard_returns_clean_empty_snapshot(self) -> None:
        reducer = SpareNormReducerService()
        recs = _masked_records([("CN-JN-01", "Q1", 0, (0.7, 12.0, 0.8, 2.0, 5.5), False)])
        shard = reducer.build_shard("only", "CN-JN-01", recs, norm_version=1)
        merged = reducer.merge_shards([shard], norm_version=1)
        empty = reducer.retract_shard(merged, shard)
        self.assertEqual(empty.valid_count, 0)
        self.assertEqual(empty.means, (0.0,) * 5)

    def test_rejects_duplicate_shard_or_version_mismatch(self) -> None:
        reducer = SpareNormReducerService()
        recs = _masked_records([("CN-JN-01", "Q1", 0, (0.7, 12.0, 0.8, 2.0, 5.5), False)], norm_version=2)
        shard = reducer.build_shard("dup", "CN-JN-01", recs, norm_version=2)
        with self.assertRaises(ReducerError):
            reducer.merge_shards([shard, shard], norm_version=2)
        with self.assertRaises(ReducerError):
            reducer.merge_shards([shard], norm_version=1)
