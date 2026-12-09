"""Unit tests for rank_weight_accum module."""

from __future__ import annotations

import math
import unittest

from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.oem_pad_masker import OemPadMaskerService
from truckpart_rank_norm.rank_weight_accum import (
    RankWeightAccumService,
    WeightAccumConfig,
    WeightAccumError,
)


def _scaled_batch(rows: list[tuple[str, int, tuple[float, ...], int, bool]], norm_version: int = 1):
    masker = OemPadMaskerService()
    imps = [
        DepotSearchImpression(
            depot_id=dep,
            query_id="Q300",
            slot_idx=slot,
            sku_code="PAD_SLOT" if pad else f"SKU{slot:02d}",
            stock_qty=0 if pad else 15,
            is_padding=pad,
            query_ts=1759999000,
            clicked=clicked,
            features=feats,
            norm_version=norm_version,
        )
        for slot, (dep, _, feats, clicked, pad) in enumerate(rows)
    ]
    return masker.mask_and_scale_batch(imps).records


class TestRankWeightAccum(unittest.TestCase):
    def test_padding_slots_have_zero_score_and_zero_gradient_contribution(self) -> None:
        accum = RankWeightAccumService()
        state = accum.initial_state(norm_version=1)
        active_only = _scaled_batch(
            [
                ("CN-JN-01", 0, (0.9, 10.0, 0.8, 3.0, 6.0), 1, False),
                ("CN-WH-02", 1, (0.4, 24.0, 0.6, 2.0, 5.2), 0, False),
            ]
        )
        with_padding = _scaled_batch(
            [
                ("CN-JN-01", 0, (0.9, 10.0, 0.8, 3.0, 6.0), 1, False),
                ("CN-WH-02", 1, (0.4, 24.0, 0.6, 2.0, 5.2), 0, False),
                ("CN-CD-03", 2, (99.0, 99.0, 99.0, 99.0, 99.0), 1, True),
            ]
        )
        d_clean = accum.accumulate_shard_delta("d1", "ALL", active_only, state)
        d_padded = accum.accumulate_shard_delta("d2", "ALL", with_padding, state)
        self.assertEqual(d_clean.grad_sum, d_padded.grad_sum)
        self.assertEqual(d_clean.loss_sum, d_padded.loss_sum)
        self.assertEqual(d_padded.padded_samples, 1)

        pad_rec = [r for r in with_padding if r.is_masked][0]
        self.assertEqual(accum.score_record(state.weights, pad_rec), 0.0)

    def test_single_micro_full_and_shuffled_gradient_accumulation_parity(self) -> None:
        accum = RankWeightAccumService()
        state = accum.initial_state(norm_version=1)
        recs = _scaled_batch(
            [
                ("CN-JN-01", 0, (0.9, 10.0, 0.8, 3.0, 6.0), 1, False),
                ("CN-WH-02", 1, (0.4, 24.0, 0.6, 2.0, 5.2), 0, False),
                ("CN-CD-03", 2, (0.7, 16.0, 0.9, 4.0, 5.8), 1, False),
                ("CN-SY-04", 3, (0.2, 48.0, 0.3, 1.0, 7.1), 0, False),
            ]
        )
        full_delta = accum.accumulate_shard_delta("full", "ALL", recs, state)
        full_next = accum.apply_gradient_step(state, [full_delta])

        single_deltas = [
            accum.accumulate_shard_delta(f"s-{i}", rec.depot_id, [rec], state)
            for i, rec in enumerate(recs)
        ]
        single_next = accum.apply_gradient_step(state, list(reversed(single_deltas)))

        self.assertEqual(full_next.weights, single_next.weights)
        self.assertEqual(full_next.state_digest, single_next.state_digest)

    def test_l2_gradient_clipping_bounds_step_magnitude(self) -> None:
        accum = RankWeightAccumService(WeightAccumConfig(grad_clip_l2=0.5, base_learning_rate=0.1))
        state = accum.initial_state(norm_version=1)
        huge_recs = _scaled_batch([("CN-JN-01", 0, (10.0, 10.0, 10.0, 10.0, 10.0), 0, False)])
        delta = accum.accumulate_shard_delta("huge", "CN-JN-01", huge_recs, state)
        nxt = accum.apply_gradient_step(state, [delta])
        self.assertLessEqual(nxt.last_grad_norm, 0.5 + 1e-12)
        step_l2 = math.sqrt(sum((a - b) ** 2 for a, b in zip(nxt.weights, state.weights)))
        self.assertLessEqual(step_l2, 0.1 * 0.5 + 1e-12)

    def test_learning_rate_decays_monotonically_with_step(self) -> None:
        accum = RankWeightAccumService(WeightAccumConfig(base_learning_rate=0.08, lr_decay_rate=0.25))
        lr0 = accum.scheduled_learning_rate(0)
        lr1 = accum.scheduled_learning_rate(1)
        lr4 = accum.scheduled_learning_rate(4)
        self.assertGreater(lr0, lr1)
        self.assertGreater(lr1, lr4)

    def test_all_masked_delta_is_noop_on_weights(self) -> None:
        accum = RankWeightAccumService()
        state = accum.initial_state(norm_version=1)
        only_pad = _scaled_batch([("CN-JN-01", 0, (1.0, 2.0, 3.0, 4.0, 5.0), 0, True)])
        delta = accum.accumulate_shard_delta("pad", "CN-JN-01", only_pad, state)
        nxt = accum.apply_gradient_step(state, [delta])
        self.assertEqual(nxt, state)

    def test_rejects_version_mismatch_and_duplicate_delta_ids(self) -> None:
        accum = RankWeightAccumService()
        state = accum.initial_state(norm_version=2)
        recs_v1 = _scaled_batch([("CN-JN-01", 0, (0.8, 12.0, 0.9, 3.0, 6.0), 1, False)], norm_version=1)
        with self.assertRaises(WeightAccumError):
            accum.accumulate_shard_delta("bad", "CN-JN-01", recs_v1, state)

        recs_v2 = _scaled_batch([("CN-JN-01", 0, (0.8, 12.0, 0.9, 3.0, 6.0), 1, False)], norm_version=2)
        delta = accum.accumulate_shard_delta("dup", "CN-JN-01", recs_v2, state)
        with self.assertRaises(WeightAccumError):
            accum.apply_gradient_step(state, [delta, delta])
