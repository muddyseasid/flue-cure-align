"""Pure stdlib HTTP JSON API server and testable router for flue_cure_align."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Any, Dict, List, Tuple
from urllib.parse import parse_qs, urlparse

from flue_cure_align.curing_ckpt_wal import (
    OptimisticLockConflictError,
    RuleNotFoundError,
)
from flue_cure_align.flue_zone_reduce import (
    RuleVersionMismatchError,
    ShardRetractionUnavailableError,
)
from flue_cure_align.pipeline import FlueCurePipeline
from flue_cure_align.scald_drift_gate import CuringCurveRule


ROUTES_CATALOG: Tuple[Dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "description": "Service liveness and active rule version"},
    {"method": "GET", "path": "/routes", "description": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/v1/curing/batches", "description": "Submit curing rack telemetry batch"},
    {"method": "GET", "path": "/api/v1/curing/state", "description": "Read active curing checkpoint and damper state"},
    {"method": "GET", "path": "/api/v1/curing/audit", "description": "Read bounded WAL audit history"},
    {"method": "POST", "path": "/api/v1/curing/rollback", "description": "Roll back or activate curing rule version"},
    {"method": "POST", "path": "/api/v1/curing/retract", "description": "Retract a late or faulty shard"},
)


class CuringApiRouter:
    """Framework-free JSON request dispatcher for unit testing and HTTP serving."""

    def __init__(self, pipeline: FlueCurePipeline) -> None:
        self._pipeline = pipeline

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body_bytes: bytes = b"",
    ) -> Tuple[int, Dict[str, Any]]:
        """Route an HTTP request and return (status_code, json_payload)."""
        parsed = urlparse(raw_path)
        path = parsed.path.rstrip("/") or "/"
        query = parse_qs(parsed.query)
        upper_method = method.upper()

        try:
            if upper_method == "GET" and path == "/healthz":
                state = self._pipeline.get_state()
                return HTTPStatus.OK, {
                    "status": "ok",
                    "service": "flue_cure_align",
                    "active_rule_version": state["active_rule_version"],
                    "lock_version": state["lock_version"],
                }

            if upper_method == "GET" and path == "/routes":
                return HTTPStatus.OK, {"routes": list(ROUTES_CATALOG)}

            if upper_method == "GET" and path == "/api/v1/curing/state":
                return HTTPStatus.OK, self._pipeline.get_state()

            if upper_method == "GET" and path == "/api/v1/curing/audit":
                limit_str = query.get("limit", ["30"])[0]
                limit = int(limit_str)
                return HTTPStatus.OK, self._pipeline.get_audit(limit=limit)

            if upper_method == "POST" and path == "/api/v1/curing/batches":
                payload = self._decode_json_object(body_bytes)
                batch_key = str(payload["batch_key"])
                records = payload["records"]
                if not isinstance(records, list):
                    raise ValueError("'records' must be a list of rack sample objects")
                watermark_ts = int(payload["watermark_ts"])
                apply_step = bool(payload.get("apply_step", True))
                exp_lock = (
                    int(payload["expected_lock_version"])
                    if "expected_lock_version" in payload and payload["expected_lock_version"] is not None
                    else None
                )
                result = self._pipeline.submit_batch(
                    batch_key=batch_key,
                    samples=records,
                    watermark_ts=watermark_ts,
                    apply_step=apply_step,
                    expected_lock_version=exp_lock,
                )
                return HTTPStatus.OK, result

            if upper_method == "POST" and path == "/api/v1/curing/rollback":
                payload = self._decode_json_object(body_bytes)
                if "register_rule" in payload and isinstance(payload["register_rule"], dict):
                    r = payload["register_rule"]
                    new_rule = CuringCurveRule(
                        rule_version=int(r["rule_version"]),
                        stage_name=str(r["stage_name"]),
                        target_dry_c=float(r["target_dry_c"]),
                        target_wet_c=float(r["target_wet_c"]),
                        target_loss_rate=float(r["target_loss_rate"]),
                    )
                    return HTTPStatus.OK, self._pipeline.register_rule(
                        new_rule, activate=bool(r.get("activate", True))
                    )
                target_ver = int(payload["target_rule_version"])
                exp_lock = (
                    int(payload["expected_lock_version"])
                    if "expected_lock_version" in payload and payload["expected_lock_version"] is not None
                    else None
                )
                return HTTPStatus.OK, self._pipeline.rollback_version(
                    target_rule_version=target_ver,
                    expected_lock_version=exp_lock,
                )

            if upper_method == "POST" and path == "/api/v1/curing/retract":
                payload = self._decode_json_object(body_bytes)
                shard_id = str(payload["shard_id"])
                reason = str(payload.get("reason", "late_shard_retraction"))
                exp_lock = (
                    int(payload["expected_lock_version"])
                    if "expected_lock_version" in payload and payload["expected_lock_version"] is not None
                    else None
                )
                return HTTPStatus.OK, self._pipeline.retract_shard(
                    shard_id=shard_id,
                    reason=reason,
                    expected_lock_version=exp_lock,
                )

            return HTTPStatus.NOT_FOUND, {
                "error": "not_found",
                "message": f"Unknown route {upper_method} {path}",
            }

        except RuleNotFoundError as exc:
            return HTTPStatus.NOT_FOUND, {"error": "rule_not_found", "message": str(exc)}
        except ShardRetractionUnavailableError as exc:
            return HTTPStatus.CONFLICT, {"error": "retraction_unavailable", "message": str(exc)}
        except OptimisticLockConflictError as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "message": str(exc)}
        except RuleVersionMismatchError as exc:
            return HTTPStatus.CONFLICT, {"error": "version_conflict", "message": str(exc)}
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            return HTTPStatus.BAD_REQUEST, {"error": "bad_request", "message": str(exc)}

    @staticmethod
    def _decode_json_object(body_bytes: bytes) -> Dict[str, Any]:
        if not body_bytes:
            raise ValueError("Request body must be a non-empty JSON object")
        decoded = json.loads(body_bytes.decode("utf-8"))
        if not isinstance(decoded, dict):
            raise ValueError("JSON payload must be an object")
        return decoded


def create_http_server(
    host: str,
    port: int,
    pipeline: FlueCurePipeline,
) -> ThreadingHTTPServer:
    """Create a ThreadingHTTPServer bound to a FlueCurePipeline instance."""
    router = CuringApiRouter(pipeline)

    class _CuringRequestHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            status, payload = router.dispatch("GET", self.path)
            self._write_json(status, payload)

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(content_len) if content_len > 0 else b""
            status, payload = router.dispatch("POST", self.path, body)
            self._write_json(status, payload)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _write_json(self, status: int, payload: Dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    return ThreadingHTTPServer((host, port), _CuringRequestHandler)
