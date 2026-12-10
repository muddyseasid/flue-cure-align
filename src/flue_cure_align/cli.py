"""Command-line interface for flue_cure_align demo, benchmark, fault-replay, and HTTP serving."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import sys
from typing import List, Optional

from flue_cure_align.cure_parity_probe import CureParityProbeService
from flue_cure_align.http_api import create_http_server
from flue_cure_align.pipeline import FlueCurePipeline


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser with demo, bench, fault-replay, and serve commands."""
    parser = argparse.ArgumentParser(
        prog="flue_cure_align",
        description="Tobacco flue-curing micro-batch alignment and WAL checkpoint engine",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo_cmd = sub.add_parser(
        "demo",
        aliases=["run"],
        help="Execute end-to-end synthetic curing alignment workflow and print JSON diagnostics",
    )
    demo_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path")

    bench_cmd = sub.add_parser(
        "bench",
        help="Run streaming throughput, P95 latency, and tracemalloc peak memory benchmark",
    )
    bench_cmd.add_argument("--items", type=int, default=800, help="Total telemetry samples")
    bench_cmd.add_argument("--batches", type=int, default=10, help="Number of streaming batches")

    sub.add_parser(
        "fault-replay",
        aliases=["fuzz"],
        help="Run six-mode batch parity matrix and WAL fault-replay checks",
    )

    serve_cmd = sub.add_parser(
        "serve",
        help="Start stdlib ThreadingHTTPServer exposing /healthz, /routes, and /api/v1/curing/*",
    )
    serve_cmd.add_argument("--host", default="127.0.0.1", help="Bind host address")
    serve_cmd.add_argument("--port", type=int, default=8000, help="Bind TCP port")
    serve_cmd.add_argument("--db", default=":memory:", help="SQLite WAL database path")

    return parser


def _print_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point returning process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in ("demo", "run"):
        pipeline = FlueCurePipeline(db_path=args.db)
        try:
            report = pipeline.run_demo_scenario()
            _print_json(report)
            return 0 if report["parity_passed"] else 1
        finally:
            pipeline.close()

    if args.command == "bench":
        probe = CureParityProbeService()
        report = probe.run_streaming_benchmark(
            total_items=args.items,
            batches=args.batches,
        )
        _print_json(asdict(report))
        return 0 if report.bounded_memory_ok else 1

    if args.command in ("fault-replay", "fuzz"):
        pipeline = FlueCurePipeline(db_path=":memory:")
        try:
            report = pipeline.run_parity_and_faults()
            _print_json(report)
            return 0 if report["passed"] else 1
        finally:
            pipeline.close()

    if args.command == "serve":
        pipeline = FlueCurePipeline(db_path=args.db)
        server = create_http_server(args.host, args.port, pipeline)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
        finally:
            server.server_close()
            pipeline.close()

    return 2


if __name__ == "__main__":
    raise SystemExit(main())

