"""Unit tests for CLI commands, coordinator workflow, and HTTP router/server."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request

from truckpart_rank_norm import RankNormCoordinator, cli
from truckpart_rank_norm.http_api import RankNormHttpRouter, make_http_server


def _sample_payload_items() -> list[dict[str, object]]:
    return [
        {
            "depot_id": "CN-JN-01",
            "query_id": "Q900",
            "slot_idx": 0,
            "sku_code": "WG9725470001",
            "stock_qty": 12,
            "is_padding": False,
            "query_ts": 1759999000,
            "clicked": 1,
            "features": [0.92, 10.0, 0.85, 3.2, 6.1],
            "norm_version": 1,
        },
        {
            "depot_id": "CN-WH-02",
            "query_id": "Q900",
            "slot_idx": 1,
            "sku_code": "PAD_SLOT",
            "stock_qty": 0,
            "is_padding": True,
            "query_ts": 1759999000,
            "clicked": 0,
            "features": [0.0, 0.0, 0.0, 0.0, 0.0],
            "norm_version": 1,
        },
        {
            "depot_id": "CN-WH-02",
            "query_id": "Q901",
            "slot_idx": 0,
            "sku_code": "AZ9725520276",
            "stock_qty": 7,
            "is_padding": False,
            "query_ts": 1759999001,
            "clicked": 0,
            "features": [0.55, 22.0, 0.65, 2.1, 5.4],
            "norm_version": 1,
        },
    ]


class TestCliHttp(unittest.TestCase):
    def test_http_healthz_routes_and_not_found_via_router(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            router = RankNormHttpRouter(coord)
            st, health = router.dispatch("GET", "/healthz")
            self.assertEqual(st, 200)
            self.assertEqual(health["status"], "ok")

            st_r, routes = router.dispatch("GET", "/routes")
            self.assertEqual(st_r, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            st_404, err = router.dispatch("GET", "/api/v1/unknown")
            self.assertEqual(st_404, 404)
            self.assertEqual(err["error"], "not_found")
        finally:
            coord.close()

    def test_http_score_commit_and_rollback_lifecycle_via_router(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            router = RankNormHttpRouter(coord)
            items = _sample_payload_items()

            st_s, scored = router.dispatch(
                "POST",
                "/api/v1/batches/score",
                json.dumps({"items": items}).encode("utf-8"),
            )
            self.assertEqual(st_s, 200)
            self.assertEqual(scored["padding_masked"], 1)

            st_c, committed = router.dispatch(
                "POST",
                "/api/v1/ledger/commit",
                json.dumps(
                    {
                        "items": items,
                        "expected_lock_rev": 1,
                        "idempotency_key": "http-c1",
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_c, 200)
            self.assertEqual(committed["norm_version"], 2)

            st_conflict, _ = router.dispatch(
                "POST",
                "/api/v1/ledger/commit",
                json.dumps(
                    {
                        "items": items,
                        "expected_lock_rev": 1,
                        "idempotency_key": "http-stale",
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_conflict, 409)

            st_rb, rb = router.dispatch(
                "POST",
                "/api/v1/ledger/rollback",
                json.dumps(
                    {
                        "target_version": 1,
                        "expected_lock_rev": committed["new_lock_rev"],
                        "idempotency_key": "http-rb1",
                    }
                ).encode("utf-8"),
            )
            self.assertEqual(st_rb, 200)
            self.assertEqual(rb["restored_version"], 1)
        finally:
            coord.close()

    def test_http_parity_probe_and_ledger_state_endpoints(self) -> None:
        coord = RankNormCoordinator(":memory:")
        try:
            router = RankNormHttpRouter(coord)
            st_l, ledger = router.dispatch("GET", "/api/v1/ledger/state")
            self.assertEqual(st_l, 200)
            self.assertEqual(ledger["active_norm_version"], 1)

            st_p, probe = router.dispatch("GET", "/api/v1/probe/parity?items=24")
            self.assertEqual(st_p, 200)
            self.assertTrue(probe["passed"])
        finally:
            coord.close()

    def test_ephemeral_port_http_server_smoke(self) -> None:
        coord = RankNormCoordinator(":memory:")
        server = make_http_server("127.0.0.1", 0, coord)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2) as resp:
                self.assertEqual(resp.status, 200)
                payload = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(payload["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)
            coord.close()

    def test_cli_demo_returns_parity_and_rollback_summary(self) -> None:
        out = cli.run_demo(":memory:")
        self.assertTrue(out["parity_passed"])
        self.assertEqual(out["rollback_restored_version"], 2)
        self.assertEqual(out["rollback_invalidated_versions"], [3])

    def test_cli_fault_replay_passes_all_checks(self) -> None:
        out = cli.run_fault_replay()
        self.assertEqual(out["journal_mode"], "wal")
        self.assertTrue(out["all_fault_checks_passed"])
