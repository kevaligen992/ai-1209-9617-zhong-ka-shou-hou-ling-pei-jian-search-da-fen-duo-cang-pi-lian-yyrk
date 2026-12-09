"""Unit tests for oem_pad_masker module."""

from __future__ import annotations

import math
import unittest

from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.oem_pad_masker import MaskerConfig, OemPadMaskerService, ScaleGuardError


def _slot(
    slot_idx: int,
    sku: str = "WG9725470001",
    stock: int = 10,
    is_pad: bool = False,
    clicked: int = 1,
    feats: tuple[float, ...] = (0.8, 12.0, 0.9, 3.0, 6.0),
) -> DepotSearchImpression:
    return DepotSearchImpression(
        depot_id="CN-JN-01",
        query_id="Q200",
        slot_idx=slot_idx,
        sku_code=sku,
        stock_qty=stock,
        is_padding=is_pad,
        query_ts=1759999000,
        clicked=clicked,
        features=feats,
    )


class TestOemPadMasker(unittest.TestCase):
    def test_padding_slots_produce_exact_zero_contributions(self) -> None:
        svc = OemPadMaskerService()
        res = svc.mask_and_scale_batch(
            [
                _slot(0, sku="WG9725470001", stock=8, is_pad=False, feats=(1.0, 10.0, 0.9, 2.0, 5.0)),
                _slot(1, sku="PAD_SLOT", stock=0, is_pad=True, feats=(99.0, 999.0, 9.0, 99.0, 99.0)),
            ],
            means=(0.0, 0.0, 0.0, 0.0, 0.0),
            variances=(1.0, 1.0, 1.0, 1.0, 1.0),
        )
        self.assertEqual(res.active_count, 1)
        self.assertEqual(res.masked_padding_count, 1)
        pad_rec = [r for r in res.records if r.slot_idx == 1][0]
        self.assertTrue(pad_rec.is_masked)
        self.assertEqual(pad_rec.mask_weight, 0.0)
        self.assertEqual(pad_rec.sanitized_features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(pad_rec.scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(pad_rec.clicked, 0)

    def test_nonfinite_and_sentinel_values_are_masked(self) -> None:
        svc = OemPadMaskerService()
        res = svc.mask_and_scale_batch(
            [
                _slot(0, feats=(0.8, float("nan"), 0.5, 2.0, 5.0)),
                _slot(1, feats=(0.8, -999.0, 0.5, 2.0, 5.0)),
                _slot(2, feats=(0.8, 24.0, 0.5, 2.0, 5.0)),
            ]
        )
        self.assertEqual(res.masked_sentinel_count, 2)
        self.assertEqual(res.active_count, 1)
        for idx in (0, 1):
            rec = [r for r in res.records if r.slot_idx == idx][0]
            self.assertTrue(rec.is_masked)
            self.assertEqual(rec.scaled_features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_zero_variance_guard_prevents_division_by_zero(self) -> None:
        svc = OemPadMaskerService(MaskerConfig(variance_floor=1e-6))
        inv_stds, zero_dims = svc.compute_safe_scales((0.0, 0.0, 4.0, -1.0, float("nan")))
        self.assertEqual(zero_dims, (0, 1, 3, 4))
        self.assertTrue(all(math.isfinite(x) for x in inv_stds))
        self.assertAlmostEqual(inv_stds[2], 0.5, places=12)

    def test_stabilized_sigmoid_handles_extreme_logits_without_overflow(self) -> None:
        svc = OemPadMaskerService()
        high = svc.stabilized_sigmoid(1e6)
        low = svc.stabilized_sigmoid(-1e6)
        nan_p = svc.stabilized_sigmoid(float("nan"))
        self.assertTrue(math.isfinite(high) and 0.99 < high <= 1.0)
        self.assertTrue(math.isfinite(low) and 0.0 <= low < 1e-6)
        self.assertEqual(nan_p, 0.5)

    def test_stabilized_masked_softmax_excludes_padding_and_extreme_overflow(self) -> None:
        svc = OemPadMaskerService(MaskerConfig(logit_clamp=40.0))
        probs = svc.stabilized_masked_softmax(
            raw_logits=(900.0, 899.0, 1200.0, -900.0),
            masks=(1.0, 1.0, 0.0, 1.0),
        )
        self.assertEqual(probs[2], 0.0)
        self.assertAlmostEqual(sum(probs), 1.0, places=12)
        self.assertGreater(probs[0], probs[1])
        self.assertEqual(svc.stabilized_masked_softmax((10.0, 20.0), (0.0, 0.0)), (0.0, 0.0))

    def test_rejects_mismatched_dimensions(self) -> None:
        svc = OemPadMaskerService(MaskerConfig(feature_dim=5))
        with self.assertRaises(ScaleGuardError):
            svc.sanitize_vector((1.0, 2.0, 3.0))
        with self.assertRaises(ScaleGuardError):
            svc.stabilized_masked_softmax((1.0, 2.0), (1.0,))
