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
        "default_cutoff_ts": 1760000000,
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
        self.fence = StockSkewFenceService(SkewFenceConfig(skew_ratio_cap=float(cfg["skew_ratio_cap"]), skew_damping_alpha=float(cfg["skew_damping_alpha"])), active_norm_version=1)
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
        """Validate, mask, reduce, damp skew, and score a multi-depot search batch."""
        active_rule = self.ledger.get_active_rule()
        ingest_report = self.ingest.ingest(raw_items)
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
        scored_slots: list[dict[str, Any]] = []
        for depot_id, recs in by_depot.items():
            scaled = self.masker.mask_and_scale_batch(recs, means=merged_stats.means, variances=merged_stats.variances)
            damp = skew_decision.damping_by_depot.get(depot_id, 1.0)
            deltas.append(self.accum.accumulate_shard_delta(f"delta-{depot_id}", depot_id, scaled.records, active_rule.weights, depot_damping=damp))
            for rec in scaled.records:
                raw_score = self.accum.score_record(active_rule.weights.weights, rec)
                prob = 0.0 if rec.is_masked else self.masker.stabilized_sigmoid(raw_score)
                scored_slots.append({
                    "depot_id": rec.depot_id, "query_id": rec.query_id, "slot_idx": rec.slot_idx,
                    "sku_code": rec.sku_code, "is_masked": rec.is_masked, "mask_reason": rec.mask_reason,
                    "score": round(raw_score, 8), "click_prob": round(prob, 8),
                })

        updated_weights = self.accum.apply_gradient_step(active_rule.weights, deltas)
        return {
            "active_norm_version": active_rule.norm_version, "lock_rev": active_rule.lock_rev,
            "total_accepted": len(ingest_report.accepted_records), "padding_masked": ingest_report.padding_marked,
            "outlier_depots": list(skew_decision.outlier_depots), "damping_by_depot": skew_decision.damping_by_depot,
            "stats": dataclasses.asdict(merged_stats), "next_weights": dataclasses.asdict(updated_weights),
            "shards": [dataclasses.asdict(s) for s in shards], "scored_slots": scored_slots,
            "_internal_stats": merged_stats, "_internal_weights": updated_weights, "_internal_shards": tuple(shards),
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
        )

    def retract_shard(self, shard_id: str, expected_lock_rev: int, idempotency_key: str) -> LedgerCommitResult:
        return self.ledger.retract_depot_shard(shard_id, expected_lock_rev, idempotency_key, self.reducer, self.fence)

    def rollback_version(self, target_version: int, expected_lock_rev: int, idempotency_key: str) -> RollbackResult:
        return self.ledger.rollback_to_version(target_version, expected_lock_rev, idempotency_key, self.fence)

    def ledger_state(self) -> dict[str, Any]:
        """Inspect active rule, version history, fenced versions, and shard statuses."""
        active = self.ledger.get_active_rule()
        return {
            "journal_mode": self.ledger.journal_mode(),
            "active_norm_version": active.norm_version,
            "lock_rev": active.lock_rev,
            "means": list(active.stats.means),
            "variances": list(active.stats.variances),
            "weights": list(active.weights.weights),
            "fenced_versions": list(self.fence.fenced_versions),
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
        """Exercise boundary faults: future leak, large offset, lock conflict, idempotency, retraction, rollback."""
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
        stale_blocked = False
        try:
            self.fence.validate_version(commit1.rule.norm_version)
        except StaleVersionError:
            stale_blocked = True
        results["rollback_restored_v1"] = rb.restored_rule.norm_version == 1
        results["stale_version_fenced"] = stale_blocked
        results["all_fault_checks_passed"] = all(
            bool(results[k])
            for k in (
                "future_window_blocked", "large_offset_parity_passed", "idempotent_replay_ok",
                "optimistic_lock_conflict_blocked", "idempotency_payload_mismatch_blocked",
                "shard_retracted", "rollback_restored_v1", "stale_version_fenced",
            )
        )
        return results
