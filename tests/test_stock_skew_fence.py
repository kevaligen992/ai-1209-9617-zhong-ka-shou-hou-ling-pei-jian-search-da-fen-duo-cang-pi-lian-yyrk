"""Unit tests for stock_skew_fence module."""

from __future__ import annotations

import unittest

from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.rank_weight_accum import GradientShardDelta
from truckpart_rank_norm.spare_norm_reducer import DepotStatShard
from truckpart_rank_norm.stock_skew_fence import (
    SkewFenceConfig,
    SkewFenceError,
    StaleVersionError,
    StockSkewFenceService,
)


def _imp(depot: str, slot: int, clicked: int, norm_version: int = 1, is_pad: bool = False) -> DepotSearchImpression:
    return DepotSearchImpression(
        depot_id=depot,
        query_id=f"Q{slot:03d}",
        slot_idx=slot,
        sku_code="PAD_SLOT" if is_pad else f"SKU{slot:03d}",
        stock_qty=0 if is_pad else 10,
        is_padding=is_pad,
        query_ts=1759999000,
        clicked=clicked,
        features=(0.8, 12.0, 0.9, 3.0, 6.0),
        norm_version=norm_version,
    )


class TestStockSkewFence(unittest.TestCase):
    def test_detects_outlier_depot_click_skew_and_applies_bounded_damping(self) -> None:
        fence = StockSkewFenceService(SkewFenceConfig(skew_ratio_cap=2.0, skew_damping_alpha=0.5, min_damping=0.25))
        records = [
            _imp("CN-JN-01", i, clicked=0) for i in range(10)
        ] + [
            _imp("CN-WH-02", i + 10, clicked=1) for i in range(4)
        ] + [
            _imp("CN-CD-03", i + 20, clicked=0) for i in range(10)
        ]
        decision = fence.evaluate_skew(records)
        self.assertIn("CN-WH-02", decision.outlier_depots)
        self.assertGreaterEqual(decision.damping_by_depot["CN-WH-02"], 0.25)
        self.assertLess(decision.damping_by_depot["CN-WH-02"], 1.0)
        self.assertEqual(decision.damping_by_depot["CN-JN-01"], 1.0)

    def test_balanced_depots_receive_unit_damping(self) -> None:
        fence = StockSkewFenceService()
        records = [
            _imp("CN-JN-01", 0, clicked=1),
            _imp("CN-JN-01", 1, clicked=0),
            _imp("CN-WH-02", 2, clicked=1),
            _imp("CN-WH-02", 3, clicked=0),
        ]
        decision = fence.evaluate_skew(records)
        self.assertEqual(decision.outlier_depots, ())
        self.assertEqual(decision.damping_by_depot["CN-JN-01"], 1.0)
        self.assertEqual(decision.damping_by_depot["CN-WH-02"], 1.0)

    def test_padding_slots_are_excluded_from_skew_denominator(self) -> None:
        fence = StockSkewFenceService()
        records = [_imp("CN-JN-01", i, clicked=0, is_pad=True) for i in range(5)]
        decision = fence.evaluate_skew(records)
        self.assertEqual(decision.total_active, 0)
        self.assertEqual(decision.damping_by_depot, {})

    def test_version_rollback_fences_superseded_versions(self) -> None:
        fence = StockSkewFenceService(active_norm_version=3)
        fence.record_rollback(target_version=1, invalidated_versions=(2, 3))
        self.assertEqual(fence.active_norm_version, 1)
        self.assertEqual(fence.fenced_versions, (2, 3))
        fence.validate_version(1)
        with self.assertRaises(StaleVersionError):
            fence.validate_version(2)
        with self.assertRaises(StaleVersionError):
            fence.validate_version(3)

    def test_filters_stale_shards_and_gradient_deltas(self) -> None:
        fence = StockSkewFenceService(active_norm_version=2)
        fence.record_rollback(target_version=1, invalidated_versions=(2,))
        s_ok = DepotStatShard("s1", "CN-JN-01", 1, 1, 0, ("0",), ("0",), ("0",), "d1")
        s_stale = DepotStatShard("s2", "CN-WH-02", 2, 1, 0, ("0",), ("0",), ("0",), "d2")
        acc_s, quar_s = fence.filter_shards_by_version([s_stale, s_ok])
        self.assertEqual([s.shard_id for s in acc_s], ["s1"])
        self.assertEqual([s.shard_id for s in quar_s], ["s2"])

        d_ok = GradientShardDelta("d1", "CN-JN-01", 1, 1, 0, ("0",), "0", "g1")
        d_stale = GradientShardDelta("d2", "CN-WH-02", 2, 1, 0, ("0",), "0", "g2")
        acc_d, quar_d = fence.filter_deltas_by_version([d_stale, d_ok])
        self.assertEqual([d.delta_id for d in acc_d], ["d1"])
        self.assertEqual([d.delta_id for d in quar_d], ["d2"])

    def test_rejects_invalid_config_thresholds(self) -> None:
        with self.assertRaises(SkewFenceError):
            SkewFenceConfig(skew_ratio_cap=0.9).validate()
        with self.assertRaises(SkewFenceError):
            SkewFenceConfig(min_damping=0.0).validate()
