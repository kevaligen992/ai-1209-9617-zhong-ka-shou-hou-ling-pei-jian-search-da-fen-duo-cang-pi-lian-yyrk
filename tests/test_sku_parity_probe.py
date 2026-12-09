"""Unit tests for sku_parity_probe module."""

from __future__ import annotations

import unittest

from truckpart_rank_norm.sku_parity_probe import ParityProbeConfig, ParityProbeError, SkuParityProbeService


class TestSkuParityProbe(unittest.TestCase):
    def test_synthetic_generator_creates_multi_depot_and_padding_mix(self) -> None:
        probe = SkuParityProbeService()
        items = probe.generate_synthetic_impressions(40, seed=17, padding_every=5)
        self.assertEqual(len(items), 40)
        depots = {r.depot_id for r in items}
        self.assertEqual(len(depots), 4)
        self.assertEqual(sum(1 for r in items if r.effective_padding()), 8)

    def test_full_micro_single_and_shuffled_depot_parity_holds(self) -> None:
        probe = SkuParityProbeService(ParityProbeConfig(parity_tolerance=1e-12, micro_batch_size=5))
        items = probe.generate_synthetic_impressions(45, seed=88)
        res = probe.verify_execution_parity(items)
        self.assertTrue(res.passed)
        self.assertEqual(res.max_mean_diff, 0.0)
        self.assertEqual(res.max_variance_diff, 0.0)
        self.assertEqual(res.max_weight_diff, 0.0)
        self.assertEqual(res.retraction_drift, 0.0)
        self.assertEqual(res.full_batch_digest, res.micro_batch_digest)
        self.assertEqual(res.full_batch_digest, res.single_item_digest)
        self.assertEqual(res.full_batch_digest, res.shuffled_depot_digest)

    def test_large_offset_parity_holds_across_all_execution_modes(self) -> None:
        probe = SkuParityProbeService(ParityProbeConfig(parity_tolerance=1e-11))
        items = probe.generate_synthetic_impressions(36, seed=404, large_offset=1e9)
        res = probe.verify_execution_parity(items)
        self.assertTrue(res.passed)
        self.assertLessEqual(res.max_variance_diff, 1e-11)

    def test_tracemalloc_memory_linearity_bounded_across_scales(self) -> None:
        probe = SkuParityProbeService()
        report = probe.measure_memory_linearity(scale_points=(60, 120, 240), chunk_size=24)
        self.assertTrue(report.passed)
        self.assertEqual(len(report.points), 3)
        self.assertLessEqual(report.growth_slope_ratio, 2.5)
        self.assertLessEqual(report.max_bytes_per_item, 16384.0)

    def test_rejects_empty_impressions_and_invalid_config(self) -> None:
        probe = SkuParityProbeService()
        with self.assertRaises(ValueError):
            probe.verify_execution_parity([])
        with self.assertRaises(ParityProbeError):
            ParityProbeConfig(parity_tolerance=0.0).validate()

    def test_quarantine_ingest_filters_future_records_during_parity_probe(self) -> None:
        probe = SkuParityProbeService()
        base = list(probe.generate_synthetic_impressions(20, seed=55))
        future_item = base[0].__class__(
            depot_id="CN-JN-01",
            query_id="Q-FUTURE",
            slot_idx=0,
            sku_code="WG9725470001",
            stock_qty=10,
            is_padding=False,
            query_ts=1760000999,
            clicked=1,
            features=(0.9, 10.0, 0.9, 3.0, 6.0),
        )
        res = probe.verify_execution_parity(base + [future_item])
        self.assertTrue(res.passed)
        self.assertEqual(res.active_records + res.padded_records, 20)
