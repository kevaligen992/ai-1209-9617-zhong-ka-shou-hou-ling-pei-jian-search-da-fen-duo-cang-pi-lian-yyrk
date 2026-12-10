"""Standard-library ThreadingHTTPServer API for ranking normalization operations."""

from __future__ import annotations

import dataclasses
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from truckpart_rank_norm.catalog_wal_ckpt import (
    IdempotencyConflictError,
    LedgerError,
    OptimisticLockConflict,
)
from truckpart_rank_norm.coordinator import RankNormCoordinator
from truckpart_rank_norm.depot_sku_ingest import FutureWindowLeakError, IngestValidationError
from truckpart_rank_norm.rank_leaderboard import RankingParityError
from truckpart_rank_norm.stock_skew_fence import StaleVersionError

REGISTERED_ROUTES: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service and WAL ledger liveness check"},
    {"method": "GET", "path": "/routes", "description": "List all HTTP API endpoints"},
    {"method": "GET", "path": "/api/v1/ledger/state", "description": "Inspect active rule version and shards"},
    {"method": "GET", "path": "/api/v1/probe/parity", "description": "Run multi-mode parity probe"},
    {"method": "POST", "path": "/api/v1/batches/score", "description": "Score and normalize depot batch"},
    {"method": "POST", "path": "/api/v1/ledger/commit", "description": "Commit batch stats and weights with lock"},
    {"method": "POST", "path": "/api/v1/ledger/commit-segments", "description": "Idempotently commit a segmented batch backfill"},
    {"method": "POST", "path": "/api/v1/ledger/rollback", "description": "Roll back active norm rule version"},
)


class RankNormHttpRouter:
    """Stateless HTTP route dispatcher delegating to RankNormCoordinator."""

    def __init__(self, coordinator: RankNormCoordinator) -> None:
        self.coordinator = coordinator

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        verb = method.upper()

        if verb == "GET" and path == "/healthz":
            state = self.coordinator.ledger_state()
            return 200, {
                "status": "ok",
                "service": "truckpart_rank_norm",
                "journal_mode": state["journal_mode"],
                "active_norm_version": state["active_norm_version"],
                "lock_rev": state["lock_rev"],
            }

        if verb == "GET" and path == "/routes":
            return 200, {"routes": list(REGISTERED_ROUTES)}

        if verb == "GET" and path == "/api/v1/ledger/state":
            return 200, self.coordinator.ledger_state()

        if verb == "GET" and path == "/api/v1/probe/parity":
            raw_items = query.get("items", ["48"])[0]
            try:
                count = max(8, min(500, int(raw_items)))
            except ValueError:
                return 400, {"error": "invalid_items_param", "detail": raw_items}
            active = self.coordinator.ledger.get_active_rule()
            synth = self.coordinator.probe.generate_synthetic_impressions(
                count, norm_version=active.norm_version
            )
            res = self.coordinator.probe.verify_execution_parity(synth)
            return 200, dataclasses.asdict(res)

        if verb == "POST" and path in {
            "/api/v1/batches/score",
            "/api/v1/ledger/commit",
            "/api/v1/ledger/commit-segments",
            "/api/v1/ledger/rollback",
        }:
            try:
                payload = json.loads(body_bytes.decode("utf-8") or "{}")
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                return 400, {"error": "invalid_json", "detail": str(exc)}
            if not isinstance(payload, dict):
                return 400, {"error": "invalid_payload", "detail": "JSON body must be an object"}
            return self._handle_post(path, payload)

        return 404, {"error": "not_found", "method": verb, "path": path}

    def _handle_post(self, path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        try:
            if path == "/api/v1/batches/score":
                items = payload.get("items", [])
                if not isinstance(items, list):
                    return 400, {"error": "invalid_items", "detail": "items must be a list"}
                scored = self.coordinator.score_batch(items)
                clean = {k: v for k, v in scored.items() if not k.startswith("_internal_")}
                return 200, clean

            if path == "/api/v1/ledger/commit":
                items = payload.get("items", [])
                expected_rev = int(payload["expected_lock_rev"])
                idem_key = str(payload["idempotency_key"])
                note = str(payload.get("note", "http_commit"))
                res = self.coordinator.commit_batch(
                    items,
                    expected_lock_rev=expected_rev,
                    idempotency_key=idem_key,
                    note=note,
                )
                return 200, {
                    "norm_version": res.rule.norm_version,
                    "new_lock_rev": res.new_lock_rev,
                    "replayed": res.replayed,
                    "committed_shard_ids": list(res.committed_shard_ids),
                }

            if path == "/api/v1/ledger/commit-segments":
                segments = payload.get("segments", [])
                if not isinstance(segments, list) or not all(isinstance(s, list) for s in segments):
                    return 400, {"error": "invalid_segments", "detail": "segments must be a list of lists"}
                expected_rev = int(payload["expected_lock_rev"])
                idem_key = str(payload["idempotency_key"])
                note = str(payload.get("note", "segmented_backfill"))
                expected_segments = payload.get("expected_segments")
                expected_int = int(expected_segments) if expected_segments is not None else None
                batch_id = payload.get("batch_id")
                res = self.coordinator.commit_segments(
                    segments,
                    expected_lock_rev=expected_rev,
                    idempotency_key=idem_key,
                    note=note,
                    expected_segments=expected_int,
                    batch_id=str(batch_id) if batch_id is not None else None,
                )
                return 200, {
                    "norm_version": res.rule.norm_version,
                    "new_lock_rev": res.new_lock_rev,
                    "replayed": res.replayed,
                    "committed_shard_ids": list(res.committed_shard_ids),
                    "batch_digest": res.batch_digest,
                    "skipped": res.skipped,
                    "skip_reason": res.skip_reason,
                }

            if path == "/api/v1/ledger/rollback":
                target_version = int(payload["target_version"])
                expected_rev = int(payload["expected_lock_rev"])
                idem_key = str(payload["idempotency_key"])
                rb = self.coordinator.rollback_version(
                    target_version=target_version,
                    expected_lock_rev=expected_rev,
                    idempotency_key=idem_key,
                )
                return 200, {
                    "restored_version": rb.restored_rule.norm_version,
                    "new_lock_rev": rb.new_lock_rev,
                    "invalidated_versions": list(rb.invalidated_versions),
                    "fenced_shard_ids": list(rb.fenced_shard_ids),
                    "replayed": rb.replayed,
                }
        except (OptimisticLockConflict, IdempotencyConflictError) as exc:
            return 409, {"error": type(exc).__name__, "detail": str(exc)}
        except (FutureWindowLeakError, StaleVersionError, IngestValidationError, LedgerError) as exc:
            return 422, {"error": type(exc).__name__, "detail": str(exc)}
        except RankingParityError as exc:
            return 500, {"error": "ranking_parity_violation", "detail": str(exc)}
        except (KeyError, TypeError, ValueError) as exc:
            return 400, {"error": "bad_request", "detail": str(exc)}
        return 404, {"error": "not_found", "path": path}


def make_http_server(
    host: str,
    port: int,
    coordinator: RankNormCoordinator,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to the given RankNormCoordinator."""
    router = RankNormHttpRouter(coordinator)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            status, body = router.dispatch("GET", self.path, b"")
            self._write_json(status, body)

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0") or 0)
            raw = self.rfile.read(length) if length > 0 else b""
            status, body = router.dispatch("POST", self.path, raw)
            self._write_json(status, body)

        def log_message(self, format: str, *args: object) -> None:
            return

        def _write_json(self, status: int, body: dict[str, Any]) -> None:
            encoded = json.dumps(body, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    return ThreadingHTTPServer((host, port), _Handler)
