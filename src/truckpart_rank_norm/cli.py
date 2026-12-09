"""Command-line interface for demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

from truckpart_rank_norm.coordinator import RankNormCoordinator
from truckpart_rank_norm.http_api import make_http_server


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Run an end-to-end multi-depot batch scoring, commit, and rollback demo."""
    coord = RankNormCoordinator(db_path=db_path)
    try:
        batch_a = coord.probe.generate_synthetic_impressions(32, seed=101, norm_version=1)
        commit_a = coord.commit_batch(
            batch_a, expected_lock_rev=1, idempotency_key="demo-commit-a", note="demo_batch_a"
        )
        batch_b = coord.probe.generate_synthetic_impressions(
            24, seed=202, norm_version=commit_a.rule.norm_version
        )
        commit_b = coord.commit_batch(
            batch_b,
            expected_lock_rev=commit_a.new_lock_rev,
            idempotency_key="demo-commit-b",
            note="demo_batch_b",
        )
        parity = coord.probe.verify_execution_parity(batch_a)
        rollback = coord.rollback_version(
            target_version=commit_a.rule.norm_version,
            expected_lock_rev=commit_b.new_lock_rev,
            idempotency_key="demo-rollback-v2",
        )
        return {
            "command": "demo",
            "committed_v2_lock_rev": commit_a.new_lock_rev,
            "committed_v3_lock_rev": commit_b.new_lock_rev,
            "rollback_restored_version": rollback.restored_rule.norm_version,
            "rollback_invalidated_versions": list(rollback.invalidated_versions),
            "parity_passed": parity.passed,
            "max_weight_diff": parity.max_weight_diff,
            "ledger_state": coord.ledger_state(),
        }
    finally:
        coord.close()


def run_bench(items: int) -> dict[str, object]:
    """Run multi-mode equivalence check and O(N) memory linearity benchmark."""
    coord = RankNormCoordinator(db_path=":memory:")
    try:
        sample_count = max(16, int(items))
        synth = coord.probe.generate_synthetic_impressions(sample_count, seed=303, norm_version=1)
        parity = coord.probe.verify_execution_parity(synth)
        scales = (max(40, sample_count // 4), max(80, sample_count // 2), sample_count)
        mem_report = coord.probe.measure_memory_linearity(scale_points=scales, chunk_size=24)
        return {
            "command": "bench",
            "items": sample_count,
            "parity": dataclasses.asdict(parity),
            "memory_linearity": {
                "passed": mem_report.passed,
                "growth_slope_ratio": mem_report.growth_slope_ratio,
                "max_bytes_per_item": mem_report.max_bytes_per_item,
                "points": [dataclasses.asdict(p) for p in mem_report.points],
            },
        }
    finally:
        coord.close()


def run_fault_replay() -> dict[str, object]:
    """Run deterministic fault-injection replay across temporal, numeric, lock, and rollback edges."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = Path(tmpdir) / "fault_replay.sqlite3"
        coord = RankNormCoordinator(db_path=db_file)
        try:
            report = coord.run_fault_replay()
            report["journal_mode"] = coord.ledger.journal_mode()
            report["command"] = "fault-replay"
            return report
        finally:
            coord.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="truckpart-rank-norm",
        description="Heavy-duty truck spare-part multi-depot search ranking normalization CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="Run multi-depot ranking normalization demo")
    bench_p = sub.add_parser("bench", help="Run parity and O(N) memory benchmark")
    bench_p.add_argument("--items", type=int, default=400, help="Number of synthetic impressions")
    sub.add_parser("fault-replay", help="Replay numerical, concurrency, and rollback edge faults")
    serve_p = sub.add_parser("serve", help="Start standard-library HTTP server")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host address")
    serve_p.add_argument("--port", type=int, default=8000, help="Bind port")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("TRUCKPART_DB_PATH", ":memory:"),
        help="SQLite ledger file path",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "demo":
        print(json.dumps(run_demo(), ensure_ascii=False, indent=2))
        return 0
    if args.command == "bench":
        print(json.dumps(run_bench(args.items), ensure_ascii=False, indent=2))
        return 0
    if args.command == "fault-replay":
        payload = run_fault_replay()
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0 if payload.get("all_fault_checks_passed") else 1
    if args.command == "serve":
        coord = RankNormCoordinator(db_path=args.db_path)
        server = make_http_server(args.host, args.port, coord)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            coord.close()
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
