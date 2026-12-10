"""SQLite WAL persistence for curing rule versions, idempotent batches, and rollbacks."""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from typing import Dict, Iterator, List, Tuple

from flue_cure_align.barn_rack_intake.contracts import VALID_ZONES
from flue_cure_align.curing_ckpt_wal.contracts import (
    ActiveCheckpointRecord,
    AuditSnapshot,
    BatchCommitReceipt,
    OptimisticLockConflictError,
    RetractionReceipt,
    RuleNotFoundError,
)
from flue_cure_align.damper_grad_step.contracts import DamperControlState
from flue_cure_align.flue_zone_reduce.contracts import (
    RackFixedAccumulator,
    RackZoneContribution,
    RetentionDecision,
    RuleVersionMismatchError,
    ShardZoneContribution,
    ZoneFixedAccumulator,
    ZoneReductionState,
)
from flue_cure_align.flue_zone_reduce.service import (
    compute_rack_totals_digest,
    compute_state_digest,
    empty_reduction_state,
)
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule

_SCHEMA_SQL = (
    "CREATE TABLE IF NOT EXISTS barn_rules ("
    "rule_version INTEGER PRIMARY KEY, stage_name TEXT NOT NULL, target_dry_c REAL NOT NULL, "
    "target_wet_c REAL NOT NULL, target_loss_rate REAL NOT NULL, scald_temp_limit_c REAL NOT NULL, "
    "scald_wet_limit_c REAL NOT NULL, green_fix_min_c REAL NOT NULL, soft_drift_threshold REAL NOT NULL, "
    "quarantine_threshold REAL NOT NULL, weight_temperature REAL NOT NULL, "
    "is_active INTEGER NOT NULL DEFAULT 0, lock_version INTEGER NOT NULL DEFAULT 1, created_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS cure_batches ("
    "batch_key TEXT PRIMARY KEY, rule_version INTEGER NOT NULL, watermark_ts INTEGER NOT NULL, "
    "active_samples INTEGER NOT NULL, masked_samples INTEGER NOT NULL, quarantined_shards_json TEXT NOT NULL, "
    "checkpoint_digest TEXT NOT NULL, status TEXT NOT NULL, committed_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS zone_checkpoints ("
    "checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, lock_version INTEGER NOT NULL, "
    "watermark_ts INTEGER NOT NULL, canonical_digest TEXT NOT NULL, reduction_state_json TEXT NOT NULL, "
    "damper_state_json TEXT NOT NULL, quarantined_shards_json TEXT NOT NULL, "
    "is_current INTEGER NOT NULL DEFAULT 1, updated_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retraction_log ("
    "retraction_id INTEGER PRIMARY KEY AUTOINCREMENT, shard_id TEXT NOT NULL, rule_version INTEGER NOT NULL, "
    "prev_digest TEXT NOT NULL, new_digest TEXT NOT NULL, reason TEXT NOT NULL, retracted_ts INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS retention_log ("
    "decision_id INTEGER PRIMARY KEY AUTOINCREMENT, rule_version INTEGER NOT NULL, watermark_ts INTEGER NOT NULL, "
    "mode TEXT NOT NULL, cells_before INTEGER NOT NULL, cells_after INTEGER NOT NULL, "
    "shards_retained_json TEXT NOT NULL, shards_compacted_json TEXT NOT NULL, "
    "compacted_shards_total_json TEXT NOT NULL DEFAULT '[]', "
    "zone_digest_before TEXT NOT NULL, zone_digest_after TEXT NOT NULL, "
    "rack_digest_before TEXT NOT NULL, rack_digest_after TEXT NOT NULL, "
    "rack_totals_digest TEXT NOT NULL DEFAULT '', "
    "reason TEXT NOT NULL, "
    "proof_digest TEXT NOT NULL, recorded_ts INTEGER NOT NULL)",
)


def default_curing_rule(rule_version: int = 1) -> CuringCurveRule:
    """Return baseline yellow-leaf curing stage curve rule."""
    return CuringCurveRule(
        rule_version=rule_version, stage_name="yellowing_stage_v1",
        target_dry_c=42.0, target_wet_c=37.0, target_loss_rate=1.8,
        scald_temp_limit_c=68.0, scald_wet_limit_c=43.0, green_fix_min_c=34.0,
        soft_drift_threshold=4.0, quarantine_threshold=12.0, weight_temperature=2.0,
    )


def _acc_to_dict(acc: ZoneFixedAccumulator | ShardZoneContribution | RackZoneContribution) -> dict:
    payload = {
        "n": acc.active_count, "loss": str(acc.sum_loss_rate_q),
        "dry": str(acc.sum_dry_bulb_q), "wet": str(acc.sum_wet_bulb_q),
        "dep": str(acc.sum_depression_q), "moist": str(acc.sum_moisture_q),
    }
    if isinstance(acc, (ShardZoneContribution, RackZoneContribution)):
        payload["mts"] = acc.max_event_ts
    return payload


def _serialize_reduction(state: ZoneReductionState) -> str:
    payload = {
        "rv": state.rule_version, "retracted": list(state.retracted_shards),
        "compacted_shards": list(state.compacted_shards),
        "zones": {z: _acc_to_dict(state.zone_accumulators[z]) for z in VALID_ZONES},
        "shards": [
            {"sid": c.shard_id, "z": c.zone, **_acc_to_dict(c)}
            for (_, _), c in sorted(state.shard_contributions.items())
        ],
        "racks": [
            {"sid": c.shard_id, "rid": c.rack_id, "z": c.zone, **_acc_to_dict(c)}
            for _, c in sorted(state.rack_contributions.items())
        ],
        "folded": [
            {
                "rid": acc.rack_id, "z": acc.zone, **_acc_to_dict(acc),
                "shards": str(acc.compacted_shard_count),
            }
            for _, acc in sorted(state.compacted_rack_accumulators.items())
        ],
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _deserialize_reduction(raw_json: str) -> ZoneReductionState:
    data = json.loads(raw_json)
    rv = int(data["rv"])
    zones = {
        z: ZoneFixedAccumulator(
            zone=z, rule_version=rv, active_count=int(d["n"]), sum_loss_rate_q=int(d["loss"]),
            sum_dry_bulb_q=int(d["dry"]), sum_wet_bulb_q=int(d["wet"]),
            sum_depression_q=int(d["dep"]), sum_moisture_q=int(d["moist"]),
        )
        for z, d in data["zones"].items()
    }
    shards: Dict[Tuple[str, str], ShardZoneContribution] = {}
    for s in data.get("shards", []):
        c = ShardZoneContribution(
            shard_id=str(s["sid"]), zone=str(s["z"]), rule_version=rv, active_count=int(s["n"]),
            sum_loss_rate_q=int(s["loss"]), sum_dry_bulb_q=int(s["dry"]), sum_wet_bulb_q=int(s["wet"]),
            sum_depression_q=int(s["dep"]), sum_moisture_q=int(s["moist"]),
            max_event_ts=int(s.get("mts", 0)),
        )
        shards[(c.shard_id, c.zone)] = c
    racks: Dict[Tuple[str, str, str], RackZoneContribution] = {}
    for r in data.get("racks", []):
        c = RackZoneContribution(
            shard_id=str(r["sid"]), rack_id=str(r["rid"]), zone=str(r["z"]), rule_version=rv,
            active_count=int(r["n"]), sum_loss_rate_q=int(r["loss"]), sum_dry_bulb_q=int(r["dry"]),
            sum_wet_bulb_q=int(r["wet"]), sum_depression_q=int(r["dep"]),
            sum_moisture_q=int(r["moist"]), max_event_ts=int(r.get("mts", 0)),
        )
        racks[(c.rack_id, c.zone, c.shard_id)] = c
    folded: Dict[Tuple[str, str], RackFixedAccumulator] = {}
    for f in data.get("folded", []):
        acc = RackFixedAccumulator(
            rack_id=str(f["rid"]), zone=str(f["z"]), rule_version=rv,
            active_count=int(f["n"]), sum_loss_rate_q=int(f["loss"]), sum_dry_bulb_q=int(f["dry"]),
            sum_wet_bulb_q=int(f["wet"]), sum_depression_q=int(f["dep"]),
            sum_moisture_q=int(f["moist"]), compacted_shard_count=int(f.get("shards", 0)),
            max_event_ts=int(f.get("mts", 0)),
        )
        folded[(acc.rack_id, acc.zone)] = acc
    state = ZoneReductionState(
        rule_version=rv, zone_accumulators=zones, shard_contributions=shards,
        retracted_shards=tuple(data.get("retracted", [])), canonical_digest=compute_state_digest(rv, zones),
        rack_contributions=racks, compacted_rack_accumulators=folded,
        compacted_shards=tuple(data.get("compacted_shards", [])),
    )
    return ZoneReductionState(
        rule_version=state.rule_version, zone_accumulators=state.zone_accumulators,
        shard_contributions=state.shard_contributions, retracted_shards=state.retracted_shards,
        canonical_digest=state.canonical_digest,
        rack_contributions=state.rack_contributions,
        compacted_rack_accumulators=state.compacted_rack_accumulators,
        compacted_shards=state.compacted_shards,
        rack_canonical_digest=compute_rack_totals_digest(state),
    )


def _serialize_damper(state: DamperControlState) -> str:
    return json.dumps(
        {"rv": state.rule_version, "step": state.step_index, "in": state.intake_damper_pct, "ex": state.exhaust_damper_pct, "fan": state.fan_hz_offset},
        sort_keys=True, separators=(",", ":"),
    )


def _deserialize_damper(raw_json: str) -> DamperControlState:
    d = json.loads(raw_json)
    return DamperControlState(
        rule_version=int(d["rv"]), step_index=int(d["step"]),
        intake_damper_pct=float(d["in"]), exhaust_damper_pct=float(d["ex"]), fan_hz_offset=float(d["fan"]),
    )


class CuringCheckpointWalStore:
    """Thread-safe SQLite WAL store for curing curve versions and batch checkpoints."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, isolation_level=None, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._journal_mode = self._init_schema()

    @property
    def journal_mode(self) -> str:
        return self._journal_mode

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @contextmanager
    def _immediate_tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("BEGIN IMMEDIATE")
            try:
                yield cur
                cur.execute("COMMIT")
            except Exception:
                cur.execute("ROLLBACK")
                raise

    def _init_schema(self) -> str:
        with self._lock:
            cur = self._conn.cursor()
            row = cur.execute("PRAGMA journal_mode=WAL").fetchone()
            mode = str(row[0]).lower() if row else "memory"
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.execute("PRAGMA busy_timeout=5000")
        with self._immediate_tx() as cur:
            for ddl in _SCHEMA_SQL:
                cur.execute(ddl)
            if cur.execute("SELECT COUNT(*) FROM barn_rules").fetchone()[0] == 0:
                self._insert_rule(cur, default_curing_rule(1), is_active=1, lock_version=1)
                self._insert_ckpt(cur, 1, 1, 0, empty_reduction_state(1), DamperControlState(1), ())
        return mode

    @staticmethod
    def _insert_rule(cur: sqlite3.Cursor, rule: CuringCurveRule, is_active: int, lock_version: int) -> None:
        cur.execute(
            "INSERT INTO barn_rules VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rule.rule_version, rule.stage_name, rule.target_dry_c, rule.target_wet_c,
                rule.target_loss_rate, rule.scald_temp_limit_c, rule.scald_wet_limit_c,
                rule.green_fix_min_c, rule.soft_drift_threshold, rule.quarantine_threshold,
                rule.weight_temperature, is_active, lock_version, int(time.time()),
            ),
        )

    @staticmethod
    def _insert_ckpt(
        cur: sqlite3.Cursor, rv: int, lock_ver: int, watermark_ts: int,
        red: ZoneReductionState, damper: DamperControlState, quarantined: Tuple[str, ...],
    ) -> None:
        cur.execute("UPDATE zone_checkpoints SET is_current = 0 WHERE is_current = 1")
        cur.execute(
            "INSERT INTO zone_checkpoints (rule_version, lock_version, watermark_ts, canonical_digest, "
            "reduction_state_json, damper_state_json, quarantined_shards_json, is_current, updated_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)",
            (rv, lock_ver, watermark_ts, red.canonical_digest, _serialize_reduction(red), _serialize_damper(damper), json.dumps(list(quarantined)), int(time.time())),
        )

    @staticmethod
    def _insert_retention(cur: sqlite3.Cursor, decision: RetentionDecision) -> None:
        cur.execute(
            "INSERT INTO retention_log (rule_version, watermark_ts, mode, cells_before, cells_after, "
            "shards_retained_json, shards_compacted_json, compacted_shards_total_json, "
            "zone_digest_before, zone_digest_after, "
            "rack_digest_before, rack_digest_after, rack_totals_digest, reason, proof_digest, recorded_ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                decision.rule_version, decision.watermark_ts, decision.mode.value,
                decision.cells_before, decision.cells_after,
                json.dumps(list(decision.shards_retained)), json.dumps(list(decision.shards_compacted)),
                json.dumps(list(decision.compacted_shards_total)),
                decision.zone_digest_before, decision.zone_digest_after,
                decision.rack_digest_before, decision.rack_digest_after,
                decision.rack_totals_digest,
                decision.reason, decision.proof_digest, int(time.time()),
            ),
        )

    @staticmethod
    def _row_to_rule(r: sqlite3.Row) -> CuringCurveRule:
        return CuringCurveRule(
            rule_version=int(r["rule_version"]), stage_name=str(r["stage_name"]),
            target_dry_c=float(r["target_dry_c"]), target_wet_c=float(r["target_wet_c"]),
            target_loss_rate=float(r["target_loss_rate"]), scald_temp_limit_c=float(r["scald_temp_limit_c"]),
            scald_wet_limit_c=float(r["scald_wet_limit_c"]), green_fix_min_c=float(r["green_fix_min_c"]),
            soft_drift_threshold=float(r["soft_drift_threshold"]), quarantine_threshold=float(r["quarantine_threshold"]),
            weight_temperature=float(r["weight_temperature"]),
        )

    def load_active_checkpoint(self) -> ActiveCheckpointRecord:
        with self._lock:
            rule_row = self._conn.execute("SELECT * FROM barn_rules WHERE is_active = 1 LIMIT 1").fetchone()
            ckpt_row = self._conn.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if rule_row is None or ckpt_row is None:
                raise RuleNotFoundError("Active curing rule or checkpoint not found")
            return ActiveCheckpointRecord(
                rule=self._row_to_rule(rule_row), lock_version=int(ckpt_row["lock_version"]),
                watermark_ts=int(ckpt_row["watermark_ts"]),
                reduction_state=_deserialize_reduction(str(ckpt_row["reduction_state_json"])),
                damper_state=_deserialize_damper(str(ckpt_row["damper_state_json"])),
                quarantined_shards=tuple(json.loads(str(ckpt_row["quarantined_shards_json"]))),
                canonical_digest=str(ckpt_row["canonical_digest"]),
            )

    def register_rule(self, rule: CuringCurveRule, activate: bool = False) -> ActiveCheckpointRecord:
        with self._immediate_tx() as cur:
            if cur.execute("SELECT 1 FROM barn_rules WHERE rule_version = ?", (rule.rule_version,)).fetchone():
                raise ValueError(f"Rule version {rule.rule_version} already exists")
            ckpt = cur.execute("SELECT lock_version, watermark_ts FROM zone_checkpoints WHERE is_current = 1 LIMIT 1").fetchone()
            next_lock = int(ckpt["lock_version"]) + 1 if ckpt else 1
            wm = int(ckpt["watermark_ts"]) if ckpt else 0
            if activate:
                cur.execute("UPDATE barn_rules SET is_active = 0 WHERE is_active = 1")
                self._insert_rule(cur, rule, is_active=1, lock_version=next_lock)
                self._insert_ckpt(cur, rule.rule_version, next_lock, wm, empty_reduction_state(rule.rule_version), DamperControlState(rule.rule_version), ())
            else:
                self._insert_rule(cur, rule, is_active=0, lock_version=1)
        return self.load_active_checkpoint()

    def commit_batch_checkpoint(
        self, batch_key: str, expected_lock_version: int, watermark_ts: int,
        reduction_state: ZoneReductionState, damper_state: DamperControlState,
        active_samples: int, masked_samples: int, quarantined_shards: Tuple[str, ...],
        retention_decision: RetentionDecision | None = None,
    ) -> BatchCommitReceipt:
        with self._immediate_tx() as cur:
            existing = cur.execute("SELECT * FROM cure_batches WHERE batch_key = ?", (batch_key,)).fetchone()
            ckpt = cur.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if ckpt is None:
                raise RuleNotFoundError("Missing active checkpoint")
            cur_rv, cur_lock = int(ckpt["rule_version"]), int(ckpt["lock_version"])
            if existing is not None:
                if int(existing["rule_version"]) != reduction_state.rule_version:
                    raise RuleVersionMismatchError(f"Batch key {batch_key} belongs to rule v{existing['rule_version']}")
                return BatchCommitReceipt(
                    batch_key=batch_key, rule_version=int(existing["rule_version"]), lock_version=cur_lock,
                    checkpoint_digest=str(existing["checkpoint_digest"]), replayed=True,
                    active_samples=int(existing["active_samples"]), masked_samples=int(existing["masked_samples"]),
                )
            if cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            if reduction_state.rule_version != cur_rv or damper_state.rule_version != cur_rv:
                raise RuleVersionMismatchError(f"Commit version mismatch against active rule v{cur_rv}")
            next_lock, resolved_wm = cur_lock + 1, max(int(ckpt["watermark_ts"]), watermark_ts)
            cur.execute("UPDATE barn_rules SET lock_version = ? WHERE rule_version = ?", (next_lock, cur_rv))
            self._insert_ckpt(cur, cur_rv, next_lock, resolved_wm, reduction_state, damper_state, quarantined_shards)
            cur.execute(
                "INSERT INTO cure_batches VALUES (?, ?, ?, ?, ?, ?, ?, 'committed', ?)",
                (batch_key, cur_rv, resolved_wm, active_samples, masked_samples, json.dumps(list(quarantined_shards)), reduction_state.canonical_digest, int(time.time())),
            )
            if retention_decision is not None:
                self._insert_retention(cur, retention_decision)
            return BatchCommitReceipt(
                batch_key=batch_key, rule_version=cur_rv, lock_version=next_lock,
                checkpoint_digest=reduction_state.canonical_digest, replayed=False,
                active_samples=active_samples, masked_samples=masked_samples,
            )

    def record_shard_retraction(
        self, shard_id: str, expected_lock_version: int, updated_reduction: ZoneReductionState,
        damper_state: DamperControlState, quarantined_shards: Tuple[str, ...], reason: str = "late_shard_retraction",
    ) -> RetractionReceipt:
        with self._immediate_tx() as cur:
            ckpt = cur.execute("SELECT * FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            if ckpt is None:
                raise RuleNotFoundError("Missing active checkpoint")
            cur_lock, cur_rv = int(ckpt["lock_version"]), int(ckpt["rule_version"])
            if cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Retraction lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            if updated_reduction.rule_version != cur_rv:
                raise RuleVersionMismatchError(f"Retraction version mismatch: v{updated_reduction.rule_version} != v{cur_rv}")
            prev_digest, next_lock = str(ckpt["canonical_digest"]), cur_lock + 1
            cur.execute("UPDATE barn_rules SET lock_version = ? WHERE rule_version = ?", (next_lock, cur_rv))
            self._insert_ckpt(cur, cur_rv, next_lock, int(ckpt["watermark_ts"]), updated_reduction, damper_state, quarantined_shards)
            cur.execute(
                "INSERT INTO retraction_log (shard_id, rule_version, prev_digest, new_digest, reason, retracted_ts) VALUES (?, ?, ?, ?, ?, ?)",
                (shard_id, cur_rv, prev_digest, updated_reduction.canonical_digest, reason, int(time.time())),
            )
            return RetractionReceipt(
                shard_id=shard_id, rule_version=cur_rv, lock_version=next_lock,
                previous_digest=prev_digest, new_digest=updated_reduction.canonical_digest, reason=reason,
            )

    def rollback_to_rule_version(self, target_rule_version: int, expected_lock_version: int | None = None) -> ActiveCheckpointRecord:
        with self._immediate_tx() as cur:
            if cur.execute("SELECT 1 FROM barn_rules WHERE rule_version = ?", (target_rule_version,)).fetchone() is None:
                raise RuleNotFoundError(f"Rule version {target_rule_version} not found")
            ckpt = cur.execute("SELECT lock_version, watermark_ts FROM zone_checkpoints WHERE is_current = 1 ORDER BY checkpoint_id DESC LIMIT 1").fetchone()
            cur_lock = int(ckpt["lock_version"]) if ckpt else 0
            wm = int(ckpt["watermark_ts"]) if ckpt else 0
            if expected_lock_version is not None and cur_lock != expected_lock_version:
                raise OptimisticLockConflictError(f"Rollback lock conflict: expected {expected_lock_version}, actual {cur_lock}")
            next_lock = cur_lock + 1
            cur.execute("UPDATE barn_rules SET is_active = 0 WHERE is_active = 1")
            cur.execute("UPDATE barn_rules SET is_active = 1, lock_version = ? WHERE rule_version = ?", (next_lock, target_rule_version))
            self._insert_ckpt(cur, target_rule_version, next_lock, wm, empty_reduction_state(target_rule_version), DamperControlState(target_rule_version), ())
        return self.load_active_checkpoint()

    def list_audit_snapshot(self, limit: int = 30) -> AuditSnapshot:
        safe_limit = max(1, min(limit, 200))
        with self._lock:
            ckpt = self.load_active_checkpoint()
            b_rows = self._conn.execute("SELECT * FROM cure_batches ORDER BY committed_ts DESC, batch_key DESC LIMIT ?", (safe_limit,)).fetchall()
            r_rows = self._conn.execute("SELECT * FROM retraction_log ORDER BY retraction_id DESC LIMIT ?", (safe_limit,)).fetchall()
            rule_rows = self._conn.execute("SELECT rule_version, stage_name, target_dry_c, target_wet_c, target_loss_rate, is_active, lock_version FROM barn_rules ORDER BY rule_version ASC").fetchall()
            ret_rows = self._conn.execute("SELECT * FROM retention_log ORDER BY decision_id DESC LIMIT ?", (safe_limit,)).fetchall()
            batches: List[dict] = [
                {"batch_key": str(r["batch_key"]), "rule_version": int(r["rule_version"]), "watermark_ts": int(r["watermark_ts"]),
                 "active_samples": int(r["active_samples"]), "masked_samples": int(r["masked_samples"]),
                 "quarantined_shards": json.loads(str(r["quarantined_shards_json"])), "checkpoint_digest": str(r["checkpoint_digest"]), "status": str(r["status"])}
                for r in b_rows
            ]
            retractions: List[dict] = [
                {"retraction_id": int(r["retraction_id"]), "shard_id": str(r["shard_id"]), "rule_version": int(r["rule_version"]),
                 "prev_digest": str(r["prev_digest"]), "new_digest": str(r["new_digest"]), "reason": str(r["reason"])}
                for r in r_rows
            ]
            rules: List[dict] = [
                {"rule_version": int(r["rule_version"]), "stage_name": str(r["stage_name"]), "target_dry_c": float(r["target_dry_c"]),
                 "target_wet_c": float(r["target_wet_c"]), "target_loss_rate": float(r["target_loss_rate"]), "is_active": bool(r["is_active"]), "lock_version": int(r["lock_version"])}
                for r in rule_rows
            ]
            retention: List[dict] = [
                {
                    "decision_id": int(r["decision_id"]), "rule_version": int(r["rule_version"]),
                    "watermark_ts": int(r["watermark_ts"]), "mode": str(r["mode"]),
                    "cells_before": int(r["cells_before"]), "cells_after": int(r["cells_after"]),
                    "shards_retained": json.loads(str(r["shards_retained_json"])),
                    "shards_compacted": json.loads(str(r["shards_compacted_json"])),
                    "compacted_shards_total": json.loads(str(r["compacted_shards_total_json"])),
                    "zone_digest_before": str(r["zone_digest_before"]),
                    "zone_digest_after": str(r["zone_digest_after"]),
                    "rack_digest_before": str(r["rack_digest_before"]),
                    "rack_digest_after": str(r["rack_digest_after"]),
                    "rack_totals_digest": str(r["rack_totals_digest"]),
                    "reason": str(r["reason"]), "proof_digest": str(r["proof_digest"]),
                    "recorded_ts": int(r["recorded_ts"]),
                }
                for r in ret_rows
            ]
            return AuditSnapshot(
                active_rule_version=ckpt.rule.rule_version, active_lock_version=ckpt.lock_version,
                journal_mode=self._journal_mode, recent_batches=tuple(batches),
                recent_retractions=tuple(retractions), registered_rules=tuple(rules),
                recent_retention=tuple(retention),
            )
