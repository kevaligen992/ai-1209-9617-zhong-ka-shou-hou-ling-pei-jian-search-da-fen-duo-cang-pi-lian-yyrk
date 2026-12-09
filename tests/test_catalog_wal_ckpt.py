"""Unit tests for catalog_wal_ckpt module."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from truckpart_rank_norm.catalog_wal_ckpt import (
    CatalogWalCkptService,
    IdempotencyConflictError,
    LedgerError,
    OptimisticLockConflict,
)
from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.oem_pad_masker import OemPadMaskerService
from truckpart_rank_norm.rank_weight_accum import RankWeightAccumService
from truckpart_rank_norm.spare_norm_reducer import SpareNormReducerService
from truckpart_rank_norm.stock_skew_fence import StaleVersionError, StockSkewFenceService


def _build_commit_artifacts(norm_version: int, seed_offset: float):
    masker = OemPadMaskerService()
    reducer = SpareNormReducerService()
    accum = RankWeightAccumService()
    imps = [
        DepotSearchImpression(
            depot_id="CN-JN-01",
            query_id="Q1",
            slot_idx=0,
            sku_code="WG9725470001",
            stock_qty=10,
            is_padding=False,
            query_ts=1759999000,
            clicked=1,
            features=(0.8 + seed_offset, 12.0, 0.9, 3.0, 6.0),
            norm_version=norm_version,
        ),
        DepotSearchImpression(
            depot_id="CN-WH-02",
            query_id="Q2",
            slot_idx=0,
            sku_code="AZ9725520276",
            stock_qty=6,
            is_padding=False,
            query_ts=1759999001,
            clicked=0,
            features=(0.4 + seed_offset, 24.0, 0.5, 2.0, 5.2),
            norm_version=norm_version,
        ),
    ]
    masked = masker.mask_and_scale_batch(imps).records
    s1 = reducer.build_shard(f"v{norm_version}-jn", "CN-JN-01", [masked[0]], norm_version=norm_version)
    s2 = reducer.build_shard(f"v{norm_version}-wh", "CN-WH-02", [masked[1]], norm_version=norm_version)
    stats = reducer.merge_shards([s1, s2], norm_version=norm_version)
    w_init = accum.initial_state(norm_version=norm_version)
    delta = accum.accumulate_shard_delta("d1", "ALL", masked, w_init)
    weights = accum.apply_gradient_step(w_init, [delta])
    return stats, weights, (s1, s2)


class TestCatalogWalCkpt(unittest.TestCase):
    def test_sqlite_wal_mode_enabled_on_file_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "wal_ledger.sqlite3"
            ledger = CatalogWalCkptService(db_path=db_path)
            try:
                self.assertEqual(ledger.journal_mode(), "wal")
                reducer = SpareNormReducerService()
                accum = RankWeightAccumService()
                entry = ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
                self.assertEqual(entry.norm_version, 1)
                self.assertEqual(entry.lock_rev, 1)
            finally:
                ledger.close()

    def test_optimistic_lock_conflict_rejects_stale_revision(self) -> None:
        ledger = CatalogWalCkptService(":memory:")
        try:
            reducer = SpareNormReducerService()
            accum = RankWeightAccumService()
            ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
            stats, weights, shards = _build_commit_artifacts(1, 0.0)
            res = ledger.commit_batch_update(1, "key-1", stats, weights, shards)
            self.assertEqual(res.new_lock_rev, 2)
            with self.assertRaises(OptimisticLockConflict):
                ledger.commit_batch_update(1, "key-stale", stats, weights, shards)
        finally:
            ledger.close()

    def test_idempotency_key_replays_identical_and_rejects_mutated_payload(self) -> None:
        ledger = CatalogWalCkptService(":memory:")
        try:
            reducer = SpareNormReducerService()
            accum = RankWeightAccumService()
            ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
            stats_a, weights_a, shards_a = _build_commit_artifacts(1, 0.0)
            c1 = ledger.commit_batch_update(1, "idem-alpha", stats_a, weights_a, shards_a)
            replay = ledger.commit_batch_update(1, "idem-alpha", stats_a, weights_a, shards_a)
            self.assertFalse(c1.replayed)
            self.assertTrue(replay.replayed)
            self.assertEqual(c1.new_lock_rev, replay.new_lock_rev)

            stats_b, weights_b, shards_b = _build_commit_artifacts(1, 0.25)
            with self.assertRaises(IdempotencyConflictError):
                ledger.commit_batch_update(1, "idem-alpha", stats_b, weights_b, shards_b)
        finally:
            ledger.close()

    def test_retract_depot_shard_updates_stats_and_blocks_double_retract(self) -> None:
        ledger = CatalogWalCkptService(":memory:")
        try:
            reducer = SpareNormReducerService()
            accum = RankWeightAccumService()
            ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
            stats, weights, shards = _build_commit_artifacts(1, 0.0)
            c1 = ledger.commit_batch_update(1, "c-retract", stats, weights, shards)
            ret = ledger.retract_depot_shard("v1-wh", c1.new_lock_rev, "ret-1", reducer)
            self.assertEqual(ret.rule.stats.valid_count, 1)
            self.assertAlmostEqual(ret.rule.stats.means[0], 0.8, places=12)

            with self.assertRaises(LedgerError):
                ledger.retract_depot_shard("v1-wh", ret.new_lock_rev, "ret-2", reducer)
        finally:
            ledger.close()

    def test_rollback_restores_previous_version_and_fences_superseded_shards(self) -> None:
        ledger = CatalogWalCkptService(":memory:")
        fence = StockSkewFenceService(active_norm_version=1)
        try:
            reducer = SpareNormReducerService()
            accum = RankWeightAccumService()
            ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
            s1, w1, sh1 = _build_commit_artifacts(1, 0.0)
            c1 = ledger.commit_batch_update(1, "c1", s1, w1, sh1, fence=fence)
            s2, w2, sh2 = _build_commit_artifacts(c1.rule.norm_version, 0.1)
            c2 = ledger.commit_batch_update(c1.new_lock_rev, "c2", s2, w2, sh2, fence=fence)

            rb = ledger.rollback_to_version(1, c2.new_lock_rev, "rb-to-v1", fence=fence)
            self.assertEqual(rb.restored_rule.norm_version, 1)
            self.assertEqual(rb.invalidated_versions, (2, 3))
            self.assertEqual(fence.active_norm_version, 1)
            with self.assertRaises(StaleVersionError):
                fence.validate_version(2)

            statuses = {sid: st for sid, _, _, st in ledger.list_shards()}
            self.assertEqual(statuses["v1-jn"], "FENCED")
            self.assertEqual(statuses["v2-wh"], "FENCED")
        finally:
            ledger.close()

    def test_rejects_commit_when_base_version_differs_from_active(self) -> None:
        ledger = CatalogWalCkptService(":memory:")
        try:
            reducer = SpareNormReducerService()
            accum = RankWeightAccumService()
            ledger.bootstrap_if_empty(reducer.empty_snapshot(1), accum.initial_state(1))
            stats, weights, shards = _build_commit_artifacts(2, 0.0)
            with self.assertRaises(LedgerError):
                ledger.commit_batch_update(1, "stale-base", stats, weights, shards)
        finally:
            ledger.close()
