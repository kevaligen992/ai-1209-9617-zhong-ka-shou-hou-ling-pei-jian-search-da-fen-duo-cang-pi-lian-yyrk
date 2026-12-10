"""End-to-end coordinator connecting all seven ranking normalization subsystems."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from truckpart_rank_norm.catalog_wal_ckpt import (
    CatalogWalCkptService,
    IdempotencyConflictError,
    LedgerCommitResult,
    OptimisticLockConflict,
    RollbackResult,
)
from truckpart_rank_norm.depot_sku_ingest import (
    DepotSearchImpression,
    DepotSkuIngestService,
    FutureWindowLeakError,
    IngestBatchConfig,
)
from truckpart_rank_norm.oem_pad_masker import MaskerConfig, OemPadMaskerService
from truckpart_rank_norm.rank_leaderboard import (
    LeaderboardConfig,
    RankLeaderboardService,
    RankingParityError,
)
from truckpart_rank_norm.rank_weight_accum import RankWeightAccumService, WeightAccumConfig
from truckpart_rank_norm.sku_parity_probe import ParityProbeConfig, SkuParityProbeService
from truckpart_rank_norm.spare_norm_reducer import ReducerConfig, SpareNormReducerService
from truckpart_rank_norm.stock_skew_fence import (
    SkewFenceConfig,
    StaleVersionError,
    StockSkewFenceService,
)


def load_defaults(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load runtime defaults from config/defaults.json or return built-in values."""
    fallback: dict[str, Any] = {
        "default_micro_batch_size": 16, "variance_floor": 1e-6, "logit_clamp": 40.0,
        "skew_ratio_cap": 3.5, "skew_damping_alpha": 0.45, "grad_clip_l2": 2.5,
        "base_learning_rate": 0.05, "lr_decay_rate": 0.02, "parity_tolerance": 1e-11,
        "default_cutoff_ts": 1760000000, "sufficiency_reference_samples": 8,
        "leaderboard_max_depot_share": 0.5, "leaderboard_share_penalty_scale": 4.0,
    }
    candidate = Path(config_path) if config_path else Path(__file__).resolve().parents[2] / "config" / "defaults.json"
    if candidate.is_file():
        fallback.update(json.loads(candidate.read_text(encoding="utf-8")))
    return fallback


class RankNormCoordinator:
    """Orchestrates ingest, masking, reduction, weight accumulation, skew gating, and WAL ledger."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        config_path: str | Path | None = None,
        window_cutoff_ts: int | None = None,
    ) -> None:
        cfg = load_defaults(config_path)
        cutoff = int(window_cutoff_ts if window_cutoff_ts is not None else cfg["default_cutoff_ts"])
        self.ingest = DepotSkuIngestService(IngestBatchConfig(window_cutoff_ts=cutoff, micro_batch_size=int(cfg["default_micro_batch_size"]), future_policy="reject"))
        self.masker = OemPadMaskerService(MaskerConfig(variance_floor=float(cfg["variance_floor"]), logit_clamp=float(cfg["logit_clamp"])))
        self.reducer = SpareNormReducerService(ReducerConfig(variance_floor=float(cfg["variance_floor"])))
        self.accum = RankWeightAccumService(WeightAccumConfig(base_learning_rate=float(cfg["base_learning_rate"]), lr_decay_rate=float(cfg["lr_decay_rate"]), grad_clip_l2=float(cfg["grad_clip_l2"]), logit_clamp=float(cfg["logit_clamp"])))
        self.fence = StockSkewFenceService(
            SkewFenceConfig(
                skew_ratio_cap=float(cfg["skew_ratio_cap"]),
                skew_damping_alpha=float(cfg["skew_damping_alpha"]),
                sufficiency_reference_samples=int(cfg["sufficiency_reference_samples"]),
            ),
            active_norm_version=1,
        )
        self.leaderboard = RankLeaderboardService(
            LeaderboardConfig(
                max_depot_share=float(cfg["leaderboard_max_depot_share"]),
                share_penalty_scale=float(cfg["leaderboard_share_penalty_scale"]),
            )
        )
        self.sufficiency_reference_samples = int(cfg["sufficiency_reference_samples"])
        self.ledger = CatalogWalCkptService(db_path=db_path)
        self.ledger.bootstrap_if_empty(self.reducer.empty_snapshot(1), self.accum.initial_state(1), note="initial_bootstrap")
        active = self.ledger.get_active_rule()
        retired = [r.norm_version for r in self.ledger.list_rule_versions() if r.norm_version != active.norm_version]
        self.fence.synchronize_version(active.norm_version, retired)
        self.probe = SkuParityProbeService(
            ParityProbeConfig(parity_tolerance=float(cfg["parity_tolerance"])),
            ingest_service=DepotSkuIngestService(IngestBatchConfig(window_cutoff_ts=cutoff, future_policy="quarantine")),
            masker_service=self.masker,
            reducer_service=self.reducer,
            accum_service=self.accum,
        )

    def close(self) -> None:
        self.ledger.close()

    def score_batch(self, raw_items: Sequence[DepotSearchImpression | Mapping[str, object]]) -> dict[str, Any]:
        """Validate, mask, reduce, damp skew, rank with depot protection, and record exposure."""
        active_rule = self.ledger.get_active_rule()
        ingest_report = self.ingest.ingest(raw_items)
        # Stale-version records are blocked before scoring so late data from a
        # rolled-back release can never rename a board or touch the ledger.
        skew_decision = self.fence.evaluate_skew(ingest_report.accepted_records, enforce_version_fence=True)
        by_depot = self.ingest.split_by_depot(ingest_report.accepted_records)
        digest_tag = ingest_report.slices[0].slice_digest if ingest_report.slices else "empty"
        shards = [
            self.reducer.build_shard(
                f"v{active_rule.norm_version}-{depot_id}-{digest_tag}",
                depot_id,
                self.masker.mask_and_scale_batch(recs).records,
                norm_version=active_rule.norm_version,
            )
            for depot_id, recs in by_depot.items()
        ]
        base_stats = active_rule.stats if active_rule.stats.valid_count > 0 else None
        merged_stats = self.reducer.merge_shards(shards, base=base_stats, norm_version=active_rule.norm_version)

        deltas = []
        scaled_records = []
        for depot_id, recs in by_depot.items():
            scaled = self.masker.mask_and_scale_batch(recs, means=merged_stats.means, variances=merged_stats.variances)
            damp = skew_decision.damping_by_depot.get(depot_id, 1.0)
            deltas.append(self.accum.accumulate_shard_delta(f"delta-{depot_id}", depot_id, scaled.records, active_rule.weights, depot_damping=damp))
            scaled_records.extend(scaled.records)

        segment_size = max(1, self.ingest.config.micro_batch_size)
        try:
            leaderboard = self.leaderboard.build_verified(
                scaled_records,
                active_rule.weights.weights,
                segment_size=segment_size,
                damping_by_depot=skew_decision.damping_by_depot,
                reference_samples=self.sufficiency_reference_samples,
            )
        except RankingParityError as exc:
            # Parity guard: never emit a leaderboard whose ranks depend on segmentation.
            raise RankingParityError(str(exc)) from exc

        protection_basis = tuple(skew_decision.protection_basis)
        recorded = self.ledger.record_exposure_batch(
            leaderboard.leaderboard_digest,
            active_rule.norm_version,
            active_rule.lock_rev,
            leaderboard.entries,
            fence=self.fence,
        )

        updated_weights = self.accum.apply_gradient_step(active_rule.weights, deltas)
        return {
            "active_norm_version": active_rule.norm_version, "lock_rev": active_rule.lock_rev,
            "total_accepted": len(ingest_report.accepted_records), "padding_masked": ingest_report.padding_marked,
            "outlier_depots": list(skew_decision.outlier_depots), "damping_by_depot": skew_decision.damping_by_depot,
            "protection_basis": [dataclasses.asdict(b) for b in protection_basis],
            "leaderboard_digest": leaderboard.leaderboard_digest,
            "leaderboard": [dataclasses.asdict(e) for e in leaderboard.entries],
            "capped_depots": list(leaderboard.capped_depots),
            "exposure_recorded": recorded,
            "stats": dataclasses.asdict(merged_stats), "next_weights": dataclasses.asdict(updated_weights),
            "shards": [dataclasses.asdict(s) for s in shards], "scored_slots": [
                {
                    "rank": e.rank, "depot_id": e.depot_id, "query_id": e.query_id, "slot_idx": e.slot_idx,
                    "sku_code": e.sku_code, "is_masked": e.is_masked, "mask_reason": e.mask_reason,
                    "score": round(e.base_score, 8), "click_prob": round(e.click_prob, 8),
                    "depot_damping": e.depot_damping, "share_penalty": round(e.share_penalty, 8),
                }
                for e in leaderboard.entries
            ],
            "_internal_stats": merged_stats, "_internal_weights": updated_weights,
            "_internal_shards": tuple(shards), "_internal_basis": protection_basis,
            "_internal_digest": leaderboard.leaderboard_digest,
        }

    def _raw_commit_hash(
        self, raw_items: Sequence[DepotSearchImpression | Mapping[str, object]], expected_lock_rev: int, note: str
    ) -> str:
        serialized = [
            dataclasses.asdict(item) if isinstance(item, DepotSearchImpression) else dict(item)
            for item in raw_items
        ]
        obj = {"expected_lock_rev": expected_lock_rev, "items": serialized, "note": note}
        return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

    def commit_batch(
        self,
        raw_items: Sequence[DepotSearchImpression | Mapping[str, object]],
        expected_lock_rev: int,
        idempotency_key: str,
        note: str = "batch_commit",
    ) -> LedgerCommitResult:
        """Score a batch and atomically commit its statistics, weights, and shards."""
        raw_hash = self._raw_commit_hash(raw_items, expected_lock_rev, note)
        cached = self.ledger.lookup_commit_idempotency(idempotency_key, raw_hash)
        if cached is not None:
            return cached
        actual_rev = self.ledger.get_current_lock_rev()
        if actual_rev != expected_lock_rev:
            raise OptimisticLockConflict(expected_lock_rev, actual_rev)
        staged = self.score_batch(raw_items)
        return self.ledger.commit_batch_update(
            expected_lock_rev=expected_lock_rev,
            idempotency_key=idempotency_key,
            stats_snapshot=staged["_internal_stats"],
            weight_snapshot=staged["_internal_weights"],
            shards=staged["_internal_shards"],
            note=note,
            fence=self.fence,
            payload_hash_override=raw_hash,
            protection_basis=staged["_internal_basis"],
            batch_digest=staged["_internal_digest"],
        )

    def _canonical_items(self, items: Sequence[DepotSearchImpression | Mapping[str, object]]) -> list[dict[str, Any]]:
        return [
            dataclasses.asdict(i) if isinstance(i, DepotSearchImpression) else dict(i)
            for i in items
        ]

    def _segment_digest(self, segment: Sequence[DepotSearchImpression | Mapping[str, object]]) -> str:
        payload = json.dumps(self._canonical_items(segment), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def _batch_identity(self, segments: Sequence[Sequence[DepotSearchImpression | Mapping[str, object]]]) -> str:
        """Content-addressed batch id shared by whole-batch and segmented uploads."""
        digest = hashlib.sha256()
        for segment in segments:
            for item in self._canonical_items(segment):
                digest.update(json.dumps(item, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return digest.hexdigest()[:32]

    def commit_segments(
        self,
        segments: Sequence[Sequence[DepotSearchImpression | Mapping[str, object]]],
        expected_lock_rev: int,
        idempotency_key: str,
        note: str = "segmented_backfill",
        expected_segments: int | None = None,
        batch_id: str | None = None,
    ) -> LedgerCommitResult:
        """Re-upload a batch in segments; commits once and ignores duplicate segment replays.

        The combined exposure set is scored as a whole, so ranks and ledger state
        match a single whole-batch commit regardless of how it was segmented.  A
        batch may also arrive one segment per call: the manifest persists each
        segment's payload and reconstruction happens once all declared segments
        have landed, driven by a shared content-addressed ``batch_id``.
        """
        total = expected_segments if expected_segments is not None else len(segments)
        if total < 1:
            raise OptimisticLockConflict(expected_lock_rev, self.ledger.get_current_lock_rev())
        batch_key = batch_id or self._batch_identity(segments)
        active_rule = self.ledger.get_active_rule()

        manifest_status = None
        saw_duplicate = False
        for idx, segment in enumerate(segments):
            segment_digest = f"{idx:03d}:{self._segment_digest(segment)}"
            try:
                is_new, manifest_status = self.ledger.register_batch_segment(
                    batch_key,
                    segment_digest,
                    active_rule.norm_version,
                    total,
                    payload_json=json.dumps(self._canonical_items(segment), sort_keys=True, separators=(",", ":")),
                )
            except LedgerError as exc:
                if "segment declaration mismatch" in str(exc):
                    return LedgerCommitResult(
                        rule=active_rule,
                        new_lock_rev=active_rule.lock_rev,
                        replayed=False,
                        committed_shard_ids=(),
                        batch_digest=batch_key,
                        skipped=True,
                        skip_reason="segment_declaration_mismatch",
                    )
                raise
            if not is_new:
                saw_duplicate = True

        # A fully-replayed batch that was already committed is a no-op on the ledger.
        if manifest_status is not None and bool(manifest_status.get("recorded")):
            existing = self.ledger.check_commit_replay(batch_key)
            if existing is not None:
                return LedgerCommitResult(
                    rule=active_rule,
                    new_lock_rev=int(existing["new_lock_rev"]),
                    replayed=True,
                    committed_shard_ids=tuple(existing["committed_shard_ids"]),
                    batch_digest=existing.get("batch_digest"),
                    skipped=True,
                    skip_reason="duplicate_segment_replay",
                )
        if saw_duplicate:
            return LedgerCommitResult(
                rule=active_rule,
                new_lock_rev=active_rule.lock_rev,
                replayed=True,
                committed_shard_ids=(),
                batch_digest=batch_key,
                skipped=True,
                skip_reason="duplicate_segment_replay",
            )

        if manifest_status is not None and not manifest_status["complete"]:
            return LedgerCommitResult(
                rule=active_rule,
                new_lock_rev=active_rule.lock_rev,
                replayed=False,
                committed_shard_ids=(),
                batch_digest=batch_key,
                skipped=True,
                skip_reason=f"awaiting_segments:{manifest_status['received_segments']}/{manifest_status['expected_segments']}",
            )

        # Reconstruct the full exposure set from persisted segments so incremental
        # uploads and single-shot uploads converge on identical ranks.
        union = self.ledger.assemble_batch_segments(batch_key) or self._canonical_items(
            [item for segment in segments for item in segment]
        )
        raw_hash = self._raw_commit_hash(union, expected_lock_rev, note)
        actual_rev = self.ledger.get_current_lock_rev()
        if actual_rev != expected_lock_rev:
            raise OptimisticLockConflict(expected_lock_rev, actual_rev)
        staged = self.score_batch(union)
        result = self.ledger.commit_batch_update(
            expected_lock_rev=expected_lock_rev,
            idempotency_key=idempotency_key,
            stats_snapshot=staged["_internal_stats"],
            weight_snapshot=staged["_internal_weights"],
            shards=staged["_internal_shards"],
            note=note,
            fence=self.fence,
            payload_hash_override=raw_hash,
            protection_basis=staged["_internal_basis"],
            batch_digest=staged["_internal_digest"],
        )
        self.ledger.mark_batch_recorded(batch_key)
        return result

    def retract_shard(self, shard_id: str, expected_lock_rev: int, idempotency_key: str) -> LedgerCommitResult:
        return self.ledger.retract_depot_shard(shard_id, expected_lock_rev, idempotency_key, self.reducer, self.fence)

    def rollback_version(self, target_version: int, expected_lock_rev: int, idempotency_key: str) -> RollbackResult:
        return self.ledger.rollback_to_version(target_version, expected_lock_rev, idempotency_key, self.fence)

    def ledger_state(self) -> dict[str, Any]:
        """Inspect active rule, protection evidence, exposure ledger, and shard statuses."""
        active = self.ledger.get_active_rule()
        return {
            "journal_mode": self.ledger.journal_mode(),
            "active_norm_version": active.norm_version,
            "lock_rev": active.lock_rev,
            "means": list(active.stats.means),
            "variances": list(active.stats.variances),
            "weights": list(active.weights.weights),
            "fenced_versions": list(self.fence.fenced_versions),
            "protection_basis": [dict(item) for item in active.protection_basis],
            "exposure_batches": [dict(item) for item in self.ledger.list_exposure_batches()],
            "versions": [
                {
                    "norm_version": r.norm_version, "lock_rev": r.lock_rev, "active": r.active,
                    "is_rolled_back": r.is_rolled_back, "valid_count": r.stats.valid_count, "note": r.note,
                }
                for r in self.ledger.list_rule_versions()
            ],
            "shards": [
                {"shard_id": sid, "depot_id": dep, "norm_version": ver, "status": st}
                for sid, dep, ver, st in self.ledger.list_shards()
            ],
        }

    def run_fault_replay(self) -> dict[str, Any]:
        """Exercise boundary faults: future leak, skew flood, segmentation, lock, retraction, rollback."""
        results: dict[str, Any] = {}
        active = self.ledger.get_active_rule()

        future_blocked = False
        try:
            self.ingest.ingest([DepotSearchImpression("CN-JN-01", "Q-FUTURE", 0, "WG9725470001", 10, False, self.ingest.config.window_cutoff_ts + 300, 1, (0.9, 10.0, 0.9, 3.0, 6.0), norm_version=active.norm_version)])
        except FutureWindowLeakError:
            future_blocked = True
        results["future_window_blocked"] = future_blocked

        large_batch = self.probe.generate_synthetic_impressions(48, seed=99, norm_version=active.norm_version, large_offset=1e9)
        large_parity = self.probe.verify_execution_parity(large_batch)
        results["large_offset_parity_passed"] = large_parity.passed
        results["large_offset_max_var_diff"] = large_parity.max_variance_diff

        # Abnormal depot floods the main board while a sparse new depot must survive.
        flood_items = self.probe.generate_synthetic_impressions(6, seed=51, norm_version=active.norm_version)
        flood_items = flood_items + tuple(
            dataclasses.replace(
                item,
                depot_id="CN-JN-01",
                query_id=f"Q-FLOOD-{idx:03d}",
                slot_idx=0,
                sku_code=f"FLOODSKU{idx:03d}",
                clicked=1,
            )
            for idx, item in enumerate(
                self.probe.generate_synthetic_impressions(24, seed=52, norm_version=active.norm_version)
            )
        )
        flood_scored = self.score_batch(flood_items)
        board_depots = {
            entry["depot_id"] for entry in flood_scored["leaderboard"][: max(1, len(flood_scored["leaderboard"]) // 2)]
        }
        results["flood_depot_capped"] = "CN-JN-01" in flood_scored["capped_depots"]
        results["main_board_diversified"] = len(board_depots) > 1
        results["protection_basis_recorded"] = bool(flood_scored["protection_basis"])
        replay_scored = self.score_batch(flood_items)
        results["exposure_not_recounted"] = (
            flood_scored["exposure_recorded"] is True and replay_scored["exposure_recorded"] is False
        )
        results["segmentation_rank_stable"] = (
            replay_scored["leaderboard_digest"] == flood_scored["leaderboard_digest"]
        )

        base_batch = self.probe.generate_synthetic_impressions(20, seed=11, norm_version=active.norm_version)
        commit1 = self.commit_batch(base_batch, expected_lock_rev=active.lock_rev, idempotency_key="replay-c1")
        replay1 = self.commit_batch(base_batch, expected_lock_rev=active.lock_rev, idempotency_key="replay-c1")
        lock_conflict = False
        try:
            self.commit_batch(base_batch, expected_lock_rev=active.lock_rev, idempotency_key="replay-stale-rev")
        except OptimisticLockConflict:
            lock_conflict = True
        results["idempotent_replay_ok"] = replay1.replayed and replay1.new_lock_rev == commit1.new_lock_rev
        results["optimistic_lock_conflict_blocked"] = lock_conflict

        idem_mismatch = False
        alt_batch = self.probe.generate_synthetic_impressions(20, seed=12, norm_version=commit1.rule.norm_version)
        try:
            self.commit_batch(alt_batch, expected_lock_rev=commit1.new_lock_rev, idempotency_key="replay-c1")
        except IdempotencyConflictError:
            idem_mismatch = True
        results["idempotency_payload_mismatch_blocked"] = idem_mismatch

        target_shard = commit1.committed_shard_ids[0]
        retracted = self.retract_shard(target_shard, expected_lock_rev=commit1.new_lock_rev, idempotency_key="replay-retract")
        results["shard_retracted"] = retracted.retracted_shard_id == target_shard

        rb = self.rollback_version(1, expected_lock_rev=retracted.new_lock_rev, idempotency_key="replay-rb")
        state_after_rollback = self.ledger_state()
        stale_blocked = False
        try:
            self.fence.validate_version(commit1.rule.norm_version)
        except StaleVersionError:
            stale_blocked = True
        results["rollback_restored_v1"] = rb.restored_rule.norm_version == 1
        results["stale_version_fenced"] = stale_blocked

        # Late data tagged with the superseded version must not rename or append anything.
        late_items = [
            self.probe.generate_synthetic_impressions(4, seed=77 + i, norm_version=commit1.rule.norm_version)[0]
            for i in range(3)
        ]
        late_blocked = False
        try:
            self.score_batch(late_items)
        except StaleVersionError:
            late_blocked = True
        state_after_late = self.ledger_state()
        results["late_version_blocked"] = late_blocked
        results["late_data_did_not_mutate_ledger"] = (
            state_after_late["versions"] == state_after_rollback["versions"]
            and state_after_late["exposure_batches"] == state_after_rollback["exposure_batches"]
            and state_after_late["active_norm_version"] == state_after_rollback["active_norm_version"]
        )

        results["all_fault_checks_passed"] = all(
            bool(results[k])
            for k in (
                "future_window_blocked", "large_offset_parity_passed", "flood_depot_capped",
                "main_board_diversified", "protection_basis_recorded", "exposure_not_recounted",
                "segmentation_rank_stable", "idempotent_replay_ok",
                "optimistic_lock_conflict_blocked", "idempotency_payload_mismatch_blocked",
                "shard_retracted", "rollback_restored_v1", "stale_version_fenced",
                "late_version_blocked", "late_data_did_not_mutate_ledger",
            )
        )
        return results
