"""Unit tests for CLI subcommands and HTTP JSON API routes."""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import threading
import unittest
from urllib.request import urlopen

from flue_cure_align.cli import main as cli_main
from flue_cure_align.http_api import CuringApiRouter, create_http_server
from flue_cure_align.pipeline import FlueCurePipeline


class TestCliAndHttpApi(unittest.TestCase):
    """Covers CLI demo/bench/fault-replay and HTTP /healthz, /routes, curing endpoints, and 404."""

    def setUp(self) -> None:
        self.pipeline = FlueCurePipeline(db_path=":memory:")
        self.router = CuringApiRouter(self.pipeline)

    def tearDown(self) -> None:
        self.pipeline.close()

    def _sample_batch_payload(self, batch_key: str = "http-b1") -> bytes:
        return json.dumps(
            {
                "batch_key": batch_key,
                "watermark_ts": 1700000000,
                "records": [
                    {
                        "sample_id": "h-1",
                        "rack_id": "rack-01",
                        "zone": "upper",
                        "shard_id": "shard-a",
                        "event_ts": 1699999900,
                        "dry_bulb_c": 42.3,
                        "wet_bulb_c": 37.1,
                        "leaf_moisture_pct": 66.0,
                        "prev_moisture_pct": 68.0,
                    },
                    {
                        "sample_id": "h-2",
                        "rack_id": "rack-02",
                        "zone": "middle",
                        "shard_id": "shard-b",
                        "event_ts": 1699999950,
                        "dry_bulb_c": 41.9,
                        "wet_bulb_c": 36.8,
                        "leaf_moisture_pct": 64.5,
                        "prev_moisture_pct": 66.4,
                    },
                ],
            }
        ).encode("utf-8")

    def test_cli_demo_outputs_valid_json_diagnostics(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = cli_main(["demo"])
        self.assertEqual(code, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["parity_passed"])
        self.assertEqual(payload["active_rule_version"], 1)
        self.assertIn("shard-scald", payload["quarantined_shards"])

    def test_cli_bench_and_fault_replay_succeed(self) -> None:
        bench_buf = io.StringIO()
        with redirect_stdout(bench_buf):
            bench_code = cli_main(["bench", "--items", "120", "--batches", "4"])
        self.assertEqual(bench_code, 0)
        bench_data = json.loads(bench_buf.getvalue())
        self.assertEqual(bench_data["total_items"], 120)
        self.assertTrue(bench_data["bounded_memory_ok"])

        fault_buf = io.StringIO()
        with redirect_stdout(fault_buf):
            fault_code = cli_main(["fault-replay"])
        self.assertEqual(fault_code, 0)
        fault_data = json.loads(fault_buf.getvalue())
        self.assertTrue(fault_data["passed"])

    def test_http_healthz_and_routes_endpoints(self) -> None:
        code_h, health = self.router.dispatch("GET", "/healthz")
        self.assertEqual(code_h, 200)
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["active_rule_version"], 1)

        code_r, routes = self.router.dispatch("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/v1/curing/batches", paths)
        self.assertIn("/api/v1/curing/state", paths)
        self.assertIn("/api/v1/curing/rollback", paths)

    def test_http_submit_batch_state_and_audit_flow(self) -> None:
        code_post, res = self.router.dispatch(
            "POST", "/api/v1/curing/batches", self._sample_batch_payload("http-b1")
        )
        self.assertEqual(code_post, 200)
        self.assertFalse(res["replayed"])
        self.assertEqual(res["intake"]["active_count"], 2)

        code_state, state = self.router.dispatch("GET", "/api/v1/curing/state")
        self.assertEqual(code_state, 200)
        self.assertEqual(state["checkpoint_digest"], res["checkpoint_digest"])

        code_audit, audit = self.router.dispatch("GET", "/api/v1/curing/audit?limit=10")
        self.assertEqual(code_audit, 200)
        self.assertEqual(len(audit["recent_batches"]), 1)

    def test_http_retract_and_rollback_endpoints(self) -> None:
        self.router.dispatch(
            "POST", "/api/v1/curing/batches", self._sample_batch_payload("http-b2")
        )
        retract_body = json.dumps({"shard_id": "shard-b", "reason": "late_drift"}).encode("utf-8")
        code_ret, ret_res = self.router.dispatch("POST", "/api/v1/curing/retract", retract_body)
        self.assertEqual(code_ret, 200)
        self.assertEqual(ret_res["shard_id"], "shard-b")

        reg_body = json.dumps(
            {
                "register_rule": {
                    "rule_version": 2,
                    "stage_name": "color_fix_v2",
                    "target_dry_c": 51.0,
                    "target_wet_c": 38.5,
                    "target_loss_rate": 2.2,
                }
            }
        ).encode("utf-8")
        code_reg, reg_res = self.router.dispatch("POST", "/api/v1/curing/rollback", reg_body)
        self.assertEqual(code_reg, 200)
        self.assertEqual(reg_res["active_rule_version"], 2)

        rb_body = json.dumps({"target_rule_version": 1}).encode("utf-8")
        code_rb, rb_res = self.router.dispatch("POST", "/api/v1/curing/rollback", rb_body)
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb_res["active_rule_version"], 1)
        self.assertTrue(rb_res["accumulators_reset"])

    def test_http_unknown_route_returns_404_and_invalid_json_returns_400(self) -> None:
        code_404, err_404 = self.router.dispatch("GET", "/api/v1/curing/unknown")
        self.assertEqual(code_404, 404)
        self.assertEqual(err_404["error"], "not_found")

        code_400, err_400 = self.router.dispatch("POST", "/api/v1/curing/batches", b"{bad")
        self.assertEqual(code_400, 400)
        self.assertEqual(err_400["error"], "bad_request")

    def test_http_optimistic_lock_conflict_returns_409(self) -> None:
        self.router.dispatch(
            "POST", "/api/v1/curing/batches", self._sample_batch_payload("http-lock-1")
        )
        stale_payload = json.loads(self._sample_batch_payload("http-lock-2").decode("utf-8"))
        stale_payload["expected_lock_version"] = 1
        code_409, err_409 = self.router.dispatch(
            "POST",
            "/api/v1/curing/batches",
            json.dumps(stale_payload).encode("utf-8"),
        )
        self.assertEqual(code_409, 409)
        self.assertEqual(err_409["error"], "version_conflict")

    def test_ephemeral_localhost_http_server_smoke(self) -> None:
        server = create_http_server("127.0.0.1", 0, self.pipeline)
        port = server.server_address[1]
        thread = threading.Thread(
            target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        thread.start()
        try:
            with urlopen(f"http://127.0.0.1:{port}/healthz", timeout=2.0) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["status"], "ok")
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
