"""Tests for per-depot sufficiency protection, ledger audit, and replay invariants."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

from truckpart_rank_norm import RankNormCoordinator
from truckpart_rank_norm.depot_sku_ingest import DepotSearchImpression
from truckpart_rank_norm.http_api import RankNormHttpRouter
from truckpart_rank_norm.oem_pad_masker import OemPadMaskerService
from truckpart_rank_norm.rank_leaderboard import (
    LeaderboardConfig,
    RankLeaderboardService,
    RankingParityError,
)
from truckpart_rank_norm.stock_skew_fence import (
    SkewFenceConfig,
    StaleVersionError,
    StockSkewFenceService,
)


def _imp(depot: str, slot: int, clicked: int, version: int = 1, sku: str | None = None) -> DepotSearchImpression:
    return DepotSearchImpression(
        depot_id=depot,
        query_id=f"Q{slot:04d}",
        slot_idx=slot % 4,
        sku_code=sku or f"SKU{slot:04d}",
        stock_qty=10,
        is_padding=False,
        query_ts=1759999000,
        clicked=clicked,
        features=(0.8, 12.0, 0.9, 3.0, 6.0),
        norm_version=version,
    )


def _flood(n_flood: int, n_tail: int, tail_clicked: int = 0, version: int = 1) -> list[DepotSearchImpression]:
    """One abnormal depot floods the board; a small new depot and a long tail coexist."""
    imps = [_imp("CN-JN-01", i, 1, version=version) for i in range(n_flood)]
    imps += [_imp("CN-WH-02", 100 + i, tail_clicked, version=version) for i in range(n_tail)]
    imps += [_imp("CN-CD-03", 200 + i, 0, version=version) for i in range(6)]
    return imps


class TestSufficiencyProtection(unittest.TestCase):
    def test_mature_outlier_gets_stricter_cap_than_sparse_depot(self) -> None:
        fence = StockSkewFenceService(SkewFenceConfig(skew_ratio_cap=2.0, sufficiency_reference_samples=8))
        decision = fence.evaluate_skew(_flood(20, 2))
        by_depot = {b.depot_id: b for b in decision.protection_basis}
        mature = by_depot["CN-JN-01"]
        sparse = by_depot["CN-WH-02"]
        self.assertEqual(mature.protection_level, "strict")
        self.assertIn(sparse.protection_level, {"light", "guarded"})
        # Sparse depots are allowed a looser cap; mature depots the full configured cap.
        self.assertEqual(mature.effective_cap, 2.0)
        self.assertGreater(sparse.effective_cap, mature.effective_cap)
        self.assertGreater(sparse.sample_sufficiency, 0.0)
        self.assertLess(sparse.sample_sufficiency, 1.0)

    def test_protection_basis_records_auditable_rationale(self) -> None:
        fence = StockSkewFenceService(SkewFenceConfig(skew_ratio_cap=2.0))
        decision = fence.evaluate_skew(_flood(20, 2))
        self.assertEqual(len(decision.protection_basis), len(decision.assessments))
        for basis in decision.protection_basis:
            self.assertIn(basis.protection_level, {"none", "light", "guarded", "standard", "strict"})
            self.assertTrue(basis.rationale)
            self.assertAlmostEqual(basis.damping_factor, decision.damping_by_depot[basis.depot_id])
            self.assertIn("samples=", basis.rationale)

    def test_sparse_long_tail_kept_while_mature_flood_is_damped(self) -> None:
        fence = StockSkewFenceService(
            SkewFenceConfig(skew_ratio_cap=2.0, skew_damping_alpha=0.5, sufficiency_reference_samples=8)
        )
        decision = fence.evaluate_skew(_flood(24, 1))
        # The single-sample tail keeps unit damping (never damped away).
        self.assertEqual(decision.damping_by_depot["CN-WH-02"], 1.0)
        # The mature flooding depot is flagged and damped.
        self.assertIn("CN-JN-01", decision.outlier_depots)
        self.assertLess(decision.damping_by_depot["CN-JN-01"], 1.0)


class TestLeaderboardProtection(unittest.TestCase):
    def _recs(self, imps: list[DepotSearchImpression]):
        return OemPadMaskerService().mask_and_scale_batch(imps).records

    def test_single_depot_cannot_occupy_main_board(self) -> None:
        imps = _flood(24, 6)
        svc = RankLeaderboardService(LeaderboardConfig(max_depot_share=0.5, min_batch_for_cap=4))
        pb = svc.build(self._recs(imps), (0.25, 0.1, 0.1, 0.1, 0.1), reference_samples=8)
        total = len(pb.entries)
        main_board = pb.entries[: (total + 1) // 2]
        self.assertIn("CN-JN-01", pb.capped_depots)
        # The top half (main board) must include non-flood depots, not only one depot.
        self.assertGreater(len({e.depot_id for e in main_board}), 1)
        self.assertLess(
            sum(1 for e in main_board if e.depot_id == "CN-JN-01"), len(main_board)
        )
        # Sparse depots retain their entries (long tail preserved); nothing dropped.
        self.assertEqual(pb.depot_entry_counts["CN-WH-02"], 6)
        self.assertEqual([e.rank for e in pb.entries], list(range(1, total + 1)))
        self.assertEqual(total, len(imps))
        # Demoted entries carry an audit penalty.
        self.assertTrue(any(e.share_penalty > 0.0 for e in pb.entries))

    def test_whole_batch_and_segmented_runs_agree(self) -> None:
        imps = _flood(16, 5)
        recs = self._recs(imps)
        svc = RankLeaderboardService()
        full = svc.build(recs, (0.25, 0.1, 0.1, 0.1, 0.1), reference_samples=8)
        for seg in (1, 3, 7, 32):
            seg_result = svc.build_segmented(recs, (0.25, 0.1, 0.1, 0.1, 0.1), seg, reference_samples=8)
            self.assertEqual(full.leaderboard_digest, seg_result.leaderboard_digest)
            self.assertEqual(full.depot_entry_counts, seg_result.depot_entry_counts)
        verified = svc.build_verified(recs, (0.25, 0.1, 0.1, 0.1, 0.1), 7, reference_samples=8)
        self.assertEqual(verified.leaderboard_digest, full.leaderboard_digest)

    def test_parity_guard_refuses_to_emit_on_mismatch(self) -> None:
        svc = RankLeaderboardService()
        with self.assertRaises(RankingParityError):
            svc.build_segmented([], (0.1,) * 5, 0)

    def test_masked_padding_slots_are_excluded_from_leaderboard(self) -> None:
        imps = _flood(10, 3) + [
            DepotSearchImpression(
                "CN-SY-04", "QPAD", 0, "PAD_SLOT", 0, True, 1759999000, 0, (9.9,) * 5, norm_version=1
            )
        ]
        pb = RankLeaderboardService().build(self._recs(imps), (0.25, 0.1, 0.1, 0.1, 0.1))
        self.assertEqual(pb.masked_count, 1)
        self.assertNotIn("CN-SY-04", pb.depot_entry_counts)
        self.assertEqual(pb.active_count, 19)


class TestExposureLedger(unittest.TestCase):
    def test_backfill_segment_replay_is_recorded_once_and_rank_stable(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            base = _flood(12, 3)
            first = coord.score_batch(base)
            second = coord.score_batch(base)
            self.assertTrue(first["exposure_recorded"])
            self.assertFalse(second["exposure_recorded"])
            self.assertEqual(first["leaderboard_digest"], second["leaderboard_digest"])
            self.assertEqual(first["leaderboard"], second["leaderboard"])
            self.assertEqual(len(coord.ledger.list_exposure_batches()), 1)
            stored = coord.ledger.get_exposure_batch(first["leaderboard_digest"])
            self.assertEqual(stored["entry_count"], len(first["leaderboard"]))
        finally:
            coord.close()

    def test_segmented_commit_matches_whole_commit_ranks_and_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            # Whole-batch commit.
            whole = RankNormCoordinator(str(Path(tmpdir) / "whole.sqlite3"))
            base = _flood(14, 4)
            try:
                cw = whole.commit_batch(base, expected_lock_rev=1, idempotency_key="whole")
                digest_whole = cw.batch_digest
                state_whole = whole.ledger_state()
            finally:
                whole.close()

            # Same batch re-uploaded in arbitrary segments, with a duplicate replay.
            seg_coord = RankNormCoordinator(str(Path(tmpdir) / "seg.sqlite3"))
            try:
                segments = [base[:5], base[5:9], base[9:], base[:5]]
                cs = seg_coord.commit_segments(
                    segments, expected_lock_rev=1, idempotency_key="seg",
                    note="segmented_backfill",
                )
                self.assertEqual(cs.rule.norm_version, cw.rule.norm_version)
                self.assertEqual(cs.batch_digest, digest_whole)
                replay = seg_coord.commit_segments(
                    segments, expected_lock_rev=1, idempotency_key="seg",
                )
                self.assertTrue(replay.replayed)
                self.assertEqual(replay.new_lock_rev, cs.new_lock_rev)
                state_seg = seg_coord.ledger_state()
                self.assertEqual(state_seg["means"], state_whole["means"])
                self.assertEqual(state_seg["weights"], state_whole["weights"])
                self.assertEqual(
                    state_seg["exposure_batches"], state_whole["exposure_batches"]
                )
            finally:
                seg_coord.close()

    def test_duplicate_segment_replay_does_not_add_ledger_entries(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            base = _flood(10, 2)
            segments = [base[:4], base[4:]]
            first = coord.commit_segments(segments, expected_lock_rev=1, idempotency_key="dup")
            self.assertFalse(first.skipped)
            entries_after_first = len(coord.ledger.list_exposure_batches())
            replay = coord.commit_segments(segments, expected_lock_rev=1, idempotency_key="dup")
            self.assertTrue(replay.replayed)
            self.assertTrue(replay.skipped)
            self.assertEqual(replay.skip_reason, "duplicate_segment_replay")
            self.assertEqual(len(coord.ledger.list_exposure_batches()), entries_after_first)
            self.assertEqual(len(coord.ledger.list_rule_versions()), 2)
        finally:
            coord.close()

    def test_incremental_one_segment_per_call_backfill_matches_whole_batch(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            whole = RankNormCoordinator(str(Path(tmpdir) / "w.sqlite3"))
            base = _flood(12, 4)
            try:
                cw = whole.commit_batch(base, expected_lock_rev=1, idempotency_key="whole")
                digest_whole = cw.batch_digest
                state_whole = whole.ledger_state()
            finally:
                whole.close()

            inc = RankNormCoordinator(str(Path(tmpdir) / "i.sqlite3"))
            try:
                segments = [base[:4], base[4:8], base[8:]]
                batch_id = "batch-inc-001"
                results = []
                for seg in segments:
                    res = inc.commit_segments(
                        [seg], expected_lock_rev=1, idempotency_key="inc",
                        expected_segments=len(segments), batch_id=batch_id,
                    )
                    results.append(res)
                # Only the final arriving segment triggers the single commit.
                self.assertTrue(results[0].skipped and results[1].skipped)
                self.assertFalse(results[-1].skipped)
                self.assertEqual(results[-1].rule.norm_version, cw.rule.norm_version)
                self.assertEqual(results[-1].batch_digest, digest_whole)
                state_inc = inc.ledger_state()
                self.assertEqual(state_inc["means"], state_whole["means"])
                self.assertEqual(state_inc["weights"], state_whole["weights"])
                self.assertEqual(
                    state_inc["exposure_batches"], state_whole["exposure_batches"]
                )
                self.assertEqual(len(inc.ledger.list_rule_versions()), 2)
            finally:
                inc.close()


class TestVersionIsolation(unittest.TestCase):
    def test_late_data_from_rolled_back_version_does_not_mutate_state(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            base = _flood(12, 4)
            c1 = coord.commit_batch(base, expected_lock_rev=1, idempotency_key="v1")
            v_old = c1.rule.norm_version  # 2
            c2 = coord.commit_batch(
                _flood(8, 3, version=v_old), expected_lock_rev=c1.new_lock_rev, idempotency_key="v2"
            )
            coord.rollback_version(1, expected_lock_rev=c2.new_lock_rev, idempotency_key="rb")
            state_before = coord.ledger_state()

            late = [_imp("CN-JN-01", 900 + i, 0, version=v_old) for i in range(5)]
            with self.assertRaises(StaleVersionError):
                coord.score_batch(late)
            with self.assertRaises(StaleVersionError):
                coord.ledger.record_exposure_batch(
                    "late-digest", v_old, state_before["lock_rev"], [], fence=coord.fence
                )
            with self.assertRaises(Exception):
                coord.commit_batch(late, expected_lock_rev=coord.ledger.get_current_lock_rev(), idempotency_key="late")
            state_after = coord.ledger_state()
            self.assertEqual(state_after["active_norm_version"], state_before["active_norm_version"])
            self.assertEqual(state_after["lock_rev"], state_before["lock_rev"])
            self.assertEqual(state_after["exposure_batches"], state_before["exposure_batches"])
            self.assertEqual(state_after["versions"], state_before["versions"])
        finally:
            coord.close()

    def test_protection_basis_persisted_in_rule_ledger(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            commit = coord.commit_batch(_flood(16, 4), expected_lock_rev=1, idempotency_key="audit")
            rule = coord.ledger.get_active_rule()
            self.assertTrue(rule.protection_basis)
            for item in rule.protection_basis:
                self.assertIn("depot_id", item)
                self.assertIn("sample_sufficiency", item)
                self.assertIn("damping_factor", item)
                self.assertIn("rationale", item)
            state = coord.ledger_state()
            self.assertTrue(state["protection_basis"])
        finally:
            coord.close()


class TestPersistentLedger(unittest.TestCase):
    def test_exposure_ledger_and_commit_idempotency_survive_reopen(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = str(Path(tmpdir) / "persist.sqlite3")
            base = _flood(12, 4)
            first = RankNormCoordinator(db)
            try:
                scored = first.score_batch(base)
                self.assertTrue(scored["exposure_recorded"])
                commit = first.commit_batch(base, expected_lock_rev=1, idempotency_key="persist-commit")
                batches_before = first.ledger.list_exposure_batches()
            finally:
                first.close()

            reopened = RankNormCoordinator(db)
            try:
                replay = reopened.commit_batch(base, expected_lock_rev=1, idempotency_key="persist-commit")
                self.assertTrue(replay.replayed)
                self.assertEqual(replay.new_lock_rev, commit.new_lock_rev)
                self.assertGreaterEqual(len(reopened.ledger.list_exposure_batches()), len(batches_before))
                self.assertEqual(len(reopened.ledger.list_rule_versions()), 2)
                # Exposure entries are the same content that was scored before reopen.
                stored = reopened.ledger.get_exposure_batch(scored["leaderboard_digest"])
                self.assertIsNotNone(stored)
                self.assertEqual(stored["entry_count"], len(scored["leaderboard"]))
            finally:
                reopened.close()


class TestHttpSegmentedCommit(unittest.TestCase):
    def test_commit_segments_route_is_idempotent_and_rank_stable(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            router = RankNormHttpRouter(coord)
            base = _flood(12, 4)
            items = [
                dataclasses.asdict(i) for i in base
            ]
            segments = [items[:4], items[4:9], items[9:], items[:4]]
            payload = {
                "segments": segments,
                "expected_lock_rev": 1,
                "idempotency_key": "http-seg",
                "expected_segments": 4,
            }
            st, body = router.dispatch("POST", "/api/v1/ledger/commit-segments", json.dumps(payload).encode())
            self.assertEqual(st, 200)
            self.assertFalse(body["skipped"])

            st2, body2 = router.dispatch("POST", "/api/v1/ledger/commit-segments", json.dumps(payload).encode())
            self.assertEqual(st2, 200)
            self.assertTrue(body2["replayed"])
            self.assertTrue(body2["skipped"])
            self.assertEqual(body2["new_lock_rev"], body["new_lock_rev"])

            st_state, state = router.dispatch("GET", "/api/v1/ledger/state")
            self.assertEqual(st_state, 200)
            self.assertEqual(len(state["exposure_batches"]), 1)
            self.assertEqual(state["protection_basis"], [dict(b) for b in coord.ledger.get_active_rule().protection_basis])
        finally:
            coord.close()

    def test_score_endpoint_exposes_leaderboard_and_basis(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            router = RankNormHttpRouter(coord)
            body = router.dispatch(
                "POST",
                "/api/v1/batches/score",
                json.dumps({"items": [dataclasses.asdict(i) for i in _flood(16, 4)]}).encode(),
            )
            self.assertEqual(body[0], 200)
            scored = body[1]
            self.assertIn("leaderboard", scored)
            self.assertIn("protection_basis", scored)
            self.assertTrue(scored["exposure_recorded"])
        finally:
            coord.close()


if __name__ == "__main__":
    unittest.main()
