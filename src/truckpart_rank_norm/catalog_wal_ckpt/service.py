"""SQLite WAL ledger with BEGIN IMMEDIATE optimistic locking, idempotency, and rollback."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import sqlite3
import time
from pathlib import Path
from typing import Sequence

from truckpart_rank_norm.rank_weight_accum.contracts import WeightStateSnapshot
from truckpart_rank_norm.spare_norm_reducer.contracts import DepotStatShard, NormStatsSnapshot
from truckpart_rank_norm.spare_norm_reducer.service import SpareNormReducerService
from truckpart_rank_norm.stock_skew_fence.service import StockSkewFenceService

from .contracts import (
    IdempotencyConflictError,
    LedgerCommitResult,
    LedgerError,
    NormRuleEntry,
    OptimisticLockConflict,
    RollbackResult,
)


def _to_json(obj: object) -> str:
    return json.dumps(dataclasses.asdict(obj), sort_keys=True, separators=(",", ":"))


def _snapshot_from_json(raw: str) -> NormStatsSnapshot:
    d = json.loads(raw)
    return NormStatsSnapshot(
        norm_version=int(d["norm_version"]),
        valid_count=int(d["valid_count"]),
        padded_count=int(d["padded_count"]),
        means=tuple(float(x) for x in d["means"]),
        variances=tuple(float(x) for x in d["variances"]),
        raw_variances=tuple(float(x) for x in d["raw_variances"]),
        anchor=tuple(str(x) for x in d["anchor"]),
        sum_delta=tuple(str(x) for x in d["sum_delta"]),
        sum_sq_delta=tuple(str(x) for x in d["sum_sq_delta"]),
        applied_shard_ids=tuple(str(x) for x in d["applied_shard_ids"]),
        snapshot_digest=str(d["snapshot_digest"]),
    )


def _weights_from_json(raw: str) -> WeightStateSnapshot:
    d = json.loads(raw)
    return WeightStateSnapshot(
        norm_version=int(d["norm_version"]),
        step_index=int(d["step_index"]),
        weights=tuple(float(x) for x in d["weights"]),
        last_learning_rate=float(d["last_learning_rate"]),
        last_grad_norm=float(d["last_grad_norm"]),
        last_mean_loss=float(d["last_mean_loss"]),
        cumulative_active_samples=int(d["cumulative_active_samples"]),
        state_digest=str(d["state_digest"]),
    )


def _shard_from_json(raw: str) -> DepotStatShard:
    d = json.loads(raw)
    return DepotStatShard(
        shard_id=str(d["shard_id"]),
        depot_id=str(d["depot_id"]),
        norm_version=int(d["norm_version"]),
        valid_count=int(d["valid_count"]),
        padded_count=int(d["padded_count"]),
        anchor=tuple(str(x) for x in d["anchor"]),
        sum_delta=tuple(str(x) for x in d["sum_delta"]),
        sum_sq_delta=tuple(str(x) for x in d["sum_sq_delta"]),
        shard_digest=str(d["shard_digest"]),
    )


class CatalogWalCkptService:
    """Persists normalization rules, shards, and idempotent commits in SQLite WAL."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
        self._conn.execute("PRAGMA busy_timeout=5000")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS ledger_meta (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                current_lock_rev INTEGER NOT NULL,
                active_norm_version INTEGER NOT NULL,
                latest_version_seq INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS norm_rules (
                norm_version INTEGER PRIMARY KEY, lock_rev INTEGER NOT NULL,
                active INTEGER NOT NULL, is_rolled_back INTEGER NOT NULL DEFAULT 0,
                stats_json TEXT NOT NULL, weights_json TEXT NOT NULL,
                created_at REAL NOT NULL, note TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS depot_shards (
                shard_id TEXT PRIMARY KEY, depot_id TEXT NOT NULL,
                norm_version INTEGER NOT NULL, status TEXT NOT NULL,
                shard_json TEXT NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS idempotency_keys (
                idem_key TEXT PRIMARY KEY, operation TEXT NOT NULL,
                payload_hash TEXT NOT NULL, response_json TEXT NOT NULL, created_at REAL NOT NULL
            );
            """
        )

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else ""

    def close(self) -> None:
        self._conn.close()

    def bootstrap_if_empty(
        self, initial_stats: NormStatsSnapshot, initial_weights: WeightStateSnapshot, note: str = "bootstrap"
    ) -> NormRuleEntry:
        """Seed version 1 checkpoint if ledger_meta is uninitialized."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            if meta is not None:
                row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(meta["active_norm_version"]),)).fetchone()
                self._conn.execute("COMMIT")
                return self._row_to_rule(row)
            now = time.time()
            s_v1 = dataclasses.replace(initial_stats, norm_version=1)
            w_v1 = dataclasses.replace(initial_weights, norm_version=1)
            self._conn.execute(
                "INSERT INTO norm_rules (norm_version, lock_rev, active, is_rolled_back, stats_json, weights_json, created_at, note) VALUES (1, 1, 1, 0, ?, ?, ?, ?)",
                (_to_json(s_v1), _to_json(w_v1), now, note),
            )
            self._conn.execute("INSERT INTO ledger_meta (id, current_lock_rev, active_norm_version, latest_version_seq) VALUES (1, 1, 1, 1)")
            row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = 1").fetchone()
            self._conn.execute("COMMIT")
            return self._row_to_rule(row)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_active_rule(self) -> NormRuleEntry:
        meta = self._conn.execute("SELECT active_norm_version FROM ledger_meta WHERE id = 1").fetchone()
        if meta is None:
            raise LedgerError("ledger has not been bootstrapped")
        row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(meta["active_norm_version"]),)).fetchone()
        if row is None:
            raise LedgerError("active norm_version missing from norm_rules")
        return self._row_to_rule(row)

    def get_current_lock_rev(self) -> int:
        meta = self._conn.execute("SELECT current_lock_rev FROM ledger_meta WHERE id = 1").fetchone()
        if meta is None:
            raise LedgerError("ledger has not been bootstrapped")
        return int(meta["current_lock_rev"])

    def list_rule_versions(self) -> tuple[NormRuleEntry, ...]:
        rows = self._conn.execute("SELECT * FROM norm_rules ORDER BY norm_version ASC").fetchall()
        return tuple(self._row_to_rule(r) for r in rows)

    def list_shards(self, status: str | None = None) -> tuple[tuple[str, str, int, str], ...]:
        sql = "SELECT shard_id, depot_id, norm_version, status FROM depot_shards"
        rows = self._conn.execute(f"{sql} ORDER BY shard_id ASC").fetchall() if status is None else self._conn.execute(f"{sql} WHERE status = ? ORDER BY shard_id ASC", (status,)).fetchall()
        return tuple((str(r["shard_id"]), str(r["depot_id"]), int(r["norm_version"]), str(r["status"])) for r in rows)

    def lookup_commit_idempotency(
        self, idempotency_key: str, payload_hash: str
    ) -> LedgerCommitResult | None:
        """Check whether a commit idempotency key already exists and verify payload hash."""
        cached = self._check_idempotency(idempotency_key, "commit_batch", payload_hash)
        if cached is None:
            return None
        data = json.loads(cached)
        row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(data["norm_version"]),)).fetchone()
        return LedgerCommitResult(
            rule=self._row_to_rule(row),
            new_lock_rev=int(data["new_lock_rev"]),
            replayed=True,
            committed_shard_ids=tuple(data["committed_shard_ids"]),
        )

    def commit_batch_update(
        self,
        expected_lock_rev: int,
        idempotency_key: str,
        stats_snapshot: NormStatsSnapshot,
        weight_snapshot: WeightStateSnapshot,
        shards: Sequence[DepotStatShard],
        note: str = "batch_commit",
        fence: StockSkewFenceService | None = None,
        payload_hash_override: str | None = None,
    ) -> LedgerCommitResult:
        """Atomically persist a new rule version and depot shards under optimistic lock."""
        if not idempotency_key.strip():
            raise LedgerError("idempotency_key must be non-empty")
        if payload_hash_override is not None:
            payload_hash = payload_hash_override
        else:
            payload_obj = {
                "expected_lock_rev": expected_lock_rev,
                "stats": dataclasses.asdict(stats_snapshot),
                "weights": dataclasses.asdict(weight_snapshot),
                "shards": [dataclasses.asdict(s) for s in sorted(shards, key=lambda x: x.shard_id)],
                "note": note,
            }
            payload_hash = hashlib.sha256(json.dumps(payload_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cached = self._check_idempotency(idempotency_key, "commit_batch", payload_hash)
            if cached is not None:
                data = json.loads(cached)
                row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(data["norm_version"]),)).fetchone()
                self._conn.execute("COMMIT")
                return LedgerCommitResult(self._row_to_rule(row), int(data["new_lock_rev"]), True, tuple(data["committed_shard_ids"]))

            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise LedgerError("ledger has not been bootstrapped")
            actual_rev, active_ver, latest_seq = int(meta["current_lock_rev"]), int(meta["active_norm_version"]), int(meta["latest_version_seq"])
            if actual_rev != expected_lock_rev:
                raise OptimisticLockConflict(expected_lock_rev, actual_rev)
            if stats_snapshot.norm_version != active_ver or weight_snapshot.norm_version != active_ver:
                raise LedgerError(f"stale base version: stats={stats_snapshot.norm_version}, weights={weight_snapshot.norm_version}, active={active_ver}")

            new_version, new_lock_rev, now = latest_seq + 1, actual_rev + 1, time.time()
            s_new = dataclasses.replace(stats_snapshot, norm_version=new_version)
            w_new = dataclasses.replace(weight_snapshot, norm_version=new_version)
            self._conn.execute("UPDATE norm_rules SET active = 0 WHERE active = 1")
            self._conn.execute(
                "INSERT INTO norm_rules (norm_version, lock_rev, active, is_rolled_back, stats_json, weights_json, created_at, note) VALUES (?, ?, 1, 0, ?, ?, ?, ?)",
                (new_version, new_lock_rev, _to_json(s_new), _to_json(w_new), now, note),
            )
            committed_ids: list[str] = []
            for shard in sorted(shards, key=lambda s: s.shard_id):
                s_stamped = dataclasses.replace(shard, norm_version=new_version)
                self._conn.execute(
                    "INSERT OR REPLACE INTO depot_shards (shard_id, depot_id, norm_version, status, shard_json, updated_at) VALUES (?, ?, ?, 'APPLIED', ?, ?)",
                    (s_stamped.shard_id, s_stamped.depot_id, new_version, _to_json(s_stamped), now),
                )
                committed_ids.append(s_stamped.shard_id)
            self._conn.execute(
                "UPDATE ledger_meta SET current_lock_rev = ?, active_norm_version = ?, latest_version_seq = ? WHERE id = 1",
                (new_lock_rev, new_version, new_version),
            )
            resp_json = json.dumps({"norm_version": new_version, "new_lock_rev": new_lock_rev, "committed_shard_ids": committed_ids}, sort_keys=True)
            self._store_idempotency(idempotency_key, "commit_batch", payload_hash, resp_json, now)
            row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (new_version,)).fetchone()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        if fence is not None:
            retired = [r.norm_version for r in self.list_rule_versions() if r.norm_version != new_version]
            fence.synchronize_version(new_version, retired)
        return LedgerCommitResult(self._row_to_rule(row), new_lock_rev, False, tuple(committed_ids))

    def retract_depot_shard(
        self,
        shard_id: str,
        expected_lock_rev: int,
        idempotency_key: str,
        reducer: SpareNormReducerService,
        fence: StockSkewFenceService | None = None,
    ) -> LedgerCommitResult:
        """Retract a previously applied depot shard and publish a clean checkpoint."""
        payload_hash = hashlib.sha256(json.dumps({"shard_id": shard_id, "expected_lock_rev": expected_lock_rev}, sort_keys=True).encode("utf-8")).hexdigest()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cached = self._check_idempotency(idempotency_key, "retract_shard", payload_hash)
            if cached is not None:
                data = json.loads(cached)
                row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(data["norm_version"]),)).fetchone()
                self._conn.execute("COMMIT")
                return LedgerCommitResult(self._row_to_rule(row), int(data["new_lock_rev"]), True, (), shard_id)

            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise LedgerError("ledger has not been bootstrapped")
            actual_rev, active_ver, latest_seq = int(meta["current_lock_rev"]), int(meta["active_norm_version"]), int(meta["latest_version_seq"])
            if actual_rev != expected_lock_rev:
                raise OptimisticLockConflict(expected_lock_rev, actual_rev)
            shard_row = self._conn.execute("SELECT * FROM depot_shards WHERE shard_id = ?", (shard_id,)).fetchone()
            if shard_row is None or str(shard_row["status"]) != "APPLIED":
                raise LedgerError(f"shard_id {shard_id!r} cannot be retracted")

            active_rule = self._row_to_rule(self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (active_ver,)).fetchone())
            aligned_shard = dataclasses.replace(_shard_from_json(str(shard_row["shard_json"])), norm_version=active_rule.stats.norm_version)
            updated_stats = reducer.retract_shard(active_rule.stats, aligned_shard)

            new_version, new_lock_rev, now = latest_seq + 1, actual_rev + 1, time.time()
            s_new = dataclasses.replace(updated_stats, norm_version=new_version)
            w_new = dataclasses.replace(active_rule.weights, norm_version=new_version)
            self._conn.execute("UPDATE norm_rules SET active = 0 WHERE active = 1")
            self._conn.execute(
                "INSERT INTO norm_rules (norm_version, lock_rev, active, is_rolled_back, stats_json, weights_json, created_at, note) VALUES (?, ?, 1, 0, ?, ?, ?, ?)",
                (new_version, new_lock_rev, _to_json(s_new), _to_json(w_new), now, f"retract:{shard_id}"),
            )
            self._conn.execute("UPDATE depot_shards SET status = 'RETRACTED', updated_at = ? WHERE shard_id = ?", (now, shard_id))
            self._conn.execute(
                "UPDATE ledger_meta SET current_lock_rev = ?, active_norm_version = ?, latest_version_seq = ? WHERE id = 1",
                (new_lock_rev, new_version, new_version),
            )
            resp_json = json.dumps({"norm_version": new_version, "new_lock_rev": new_lock_rev}, sort_keys=True)
            self._store_idempotency(idempotency_key, "retract_shard", payload_hash, resp_json, now)
            row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (new_version,)).fetchone()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        if fence is not None:
            retired = [r.norm_version for r in self.list_rule_versions() if r.norm_version != new_version]
            fence.synchronize_version(new_version, retired)
        return LedgerCommitResult(self._row_to_rule(row), new_lock_rev, False, (), shard_id)

    def rollback_to_version(
        self, target_version: int, expected_lock_rev: int, idempotency_key: str, fence: StockSkewFenceService | None = None
    ) -> RollbackResult:
        """Roll back active rule to target_version and fence superseded versions and shards."""
        payload_hash = hashlib.sha256(json.dumps({"target_version": target_version, "expected_lock_rev": expected_lock_rev}, sort_keys=True).encode("utf-8")).hexdigest()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cached = self._check_idempotency(idempotency_key, "rollback", payload_hash)
            if cached is not None:
                data = json.loads(cached)
                row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (int(data["restored_version"]),)).fetchone()
                self._conn.execute("COMMIT")
                return RollbackResult(self._row_to_rule(row), int(data["new_lock_rev"]), tuple(int(v) for v in data["invalidated_versions"]), tuple(str(s) for s in data["fenced_shard_ids"]), True)

            meta = self._conn.execute("SELECT * FROM ledger_meta WHERE id = 1").fetchone()
            if meta is None:
                raise LedgerError("ledger has not been bootstrapped")
            actual_rev = int(meta["current_lock_rev"])
            if actual_rev != expected_lock_rev:
                raise OptimisticLockConflict(expected_lock_rev, actual_rev)
            if self._conn.execute("SELECT 1 FROM norm_rules WHERE norm_version = ?", (target_version,)).fetchone() is None:
                raise LedgerError(f"target norm_version {target_version} does not exist")

            invalidated = [int(r["norm_version"]) for r in self._conn.execute("SELECT norm_version FROM norm_rules WHERE norm_version > ? ORDER BY norm_version ASC", (target_version,)).fetchall()]
            fenced_shards = [str(r["shard_id"]) for r in self._conn.execute("SELECT shard_id FROM depot_shards WHERE norm_version > ? ORDER BY shard_id ASC", (target_version,)).fetchall()]
            new_lock_rev, now = actual_rev + 1, time.time()
            self._conn.execute("UPDATE norm_rules SET active = 0")
            self._conn.execute("UPDATE norm_rules SET active = 0, is_rolled_back = 1 WHERE norm_version > ?", (target_version,))
            self._conn.execute("UPDATE norm_rules SET active = 1, is_rolled_back = 0, lock_rev = ? WHERE norm_version = ?", (new_lock_rev, target_version))
            self._conn.execute("UPDATE depot_shards SET status = 'FENCED', updated_at = ? WHERE norm_version > ?", (now, target_version))
            self._conn.execute("UPDATE ledger_meta SET current_lock_rev = ?, active_norm_version = ? WHERE id = 1", (new_lock_rev, target_version))
            resp_json = json.dumps({"restored_version": target_version, "new_lock_rev": new_lock_rev, "invalidated_versions": invalidated, "fenced_shard_ids": fenced_shards}, sort_keys=True)
            self._store_idempotency(idempotency_key, "rollback", payload_hash, resp_json, now)
            restored_row = self._conn.execute("SELECT * FROM norm_rules WHERE norm_version = ?", (target_version,)).fetchone()
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        if fence is not None:
            fence.record_rollback(target_version, invalidated)
        return RollbackResult(self._row_to_rule(restored_row), new_lock_rev, tuple(invalidated), tuple(fenced_shards), False)

    def _check_idempotency(self, idem_key: str, operation: str, payload_hash: str) -> str | None:
        row = self._conn.execute("SELECT operation, payload_hash, response_json FROM idempotency_keys WHERE idem_key = ?", (idem_key,)).fetchone()
        if row is None:
            return None
        if str(row["operation"]) != operation or str(row["payload_hash"]) != payload_hash:
            raise IdempotencyConflictError(idem_key)
        return str(row["response_json"])

    def _store_idempotency(self, idem_key: str, operation: str, payload_hash: str, response_json: str, created_at: float) -> None:
        self._conn.execute("INSERT INTO idempotency_keys (idem_key, operation, payload_hash, response_json, created_at) VALUES (?, ?, ?, ?, ?)", (idem_key, operation, payload_hash, response_json, created_at))

    @staticmethod
    def _row_to_rule(row: sqlite3.Row) -> NormRuleEntry:
        return NormRuleEntry(
            norm_version=int(row["norm_version"]),
            lock_rev=int(row["lock_rev"]),
            active=bool(row["active"]),
            is_rolled_back=bool(row["is_rolled_back"]),
            stats=_snapshot_from_json(str(row["stats_json"])),
            weights=_weights_from_json(str(row["weights_json"])),
            created_at=float(row["created_at"]),
            note=str(row["note"]),
        )
