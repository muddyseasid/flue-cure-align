"""End-to-end flue-curing micro-batch alignment pipeline coordinating all seven modules."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Iterable, List, Mapping, Sequence

from flue_cure_align.barn_rack_intake import BarnRackIntakeService, IntakePolicy, RackSample, parse_rack_sample
from flue_cure_align.cure_parity_probe import CureParityProbeService, generate_synthetic_curing_samples
from flue_cure_align.curing_ckpt_wal import CuringCheckpointWalStore
from flue_cure_align.damper_grad_step import DamperGradStepService
from flue_cure_align.flue_zone_reduce import (
    FlueZoneReduceService,
    RetentionMode,
    RetentionPolicy,
)
from flue_cure_align.leaf_moisture_scale import LeafMoistureScaleService
from flue_cure_align.scald_drift_gate import CuringCurveRule, ScaldDriftGateService


class FlueCurePipeline:
    """Coordinates intake, scaling, fixed-point reduction, drift gating, damper stepping, and WAL."""

    def __init__(
        self,
        db_path: str = ":memory:",
        retention_policy: RetentionPolicy | None = None,
    ) -> None:
        self._store = CuringCheckpointWalStore(db_path=db_path)
        self._intake = BarnRackIntakeService()
        self._scaler = LeafMoistureScaleService()
        self._reducer = FlueZoneReduceService()
        self._drift = ScaldDriftGateService()
        self._damper = DamperGradStepService()
        self._probe = CureParityProbeService()
        self._retention_policy = retention_policy

    def close(self) -> None:
        self._store.close()

    def submit_batch(
        self, batch_key: str, samples: Iterable[RackSample | Mapping[str, Any]],
        watermark_ts: int, apply_step: bool = True, expected_lock_version: int | None = None,
    ) -> Dict[str, Any]:
        """Ingest, scale, reduce, drift-gate, step dampers, and commit to WAL."""
        ckpt = self._store.load_active_checkpoint()
        active_rule = ckpt.rule
        lock_ver = ckpt.lock_version if expected_lock_version is None else expected_lock_version
        parsed: List[RackSample] = [s if isinstance(s, RackSample) else parse_rack_sample(s) for s in samples]
        effective_wm = max(ckpt.watermark_ts, watermark_ts)

        intake_res = self._intake.ingest_batch(parsed, IntakePolicy(watermark_ts=effective_wm))
        scaled_res = self._scaler.transform_records(intake_res.records)
        batch_red = self._reducer.reduce_records(scaled_res.records, rule_version=active_rule.rule_version)
        merged_red = self._reducer.merge_states(ckpt.reduction_state, batch_red)
        drift_report = self._drift.evaluate_state(merged_red, active_rule)

        next_damper, step_applied, effective_lr = ckpt.damper_state, False, 0.0
        if apply_step:
            grad_acc = self._damper.accumulate_reduction(
                self._damper.empty_accumulator(active_rule.rule_version),
                batch_red, active_rule,
                shard_weights=drift_report.shard_weights if drift_report.shard_weights else None,
            )
            step_out = self._damper.apply_step(ckpt.damper_state, grad_acc, drift_report=drift_report)
            next_damper, step_applied, effective_lr = step_out.new_state, step_out.applied_step, step_out.effective_lr

        committed_red, retention = self._reducer.adjudicate_retention(
            merged_red, effective_wm, self._retention_policy
        )

        receipt = self._store.commit_batch_checkpoint(
            batch_key=batch_key, expected_lock_version=lock_ver, watermark_ts=effective_wm,
            reduction_state=committed_red, damper_state=next_damper,
            active_samples=intake_res.summary.active_count, masked_samples=intake_res.summary.masked_count,
            quarantined_shards=drift_report.quarantined_shards,
            retention_decision=retention if retention.mode is RetentionMode.COMPACTED else None,
        )
        latest = self._store.load_active_checkpoint()
        summaries = self._reducer.summarize_zones(latest.reduction_state)
        rack_summaries = self._reducer.summarize_racks(latest.reduction_state)
        return {
            "batch_key": receipt.batch_key, "replayed": receipt.replayed,
            "rule_version": receipt.rule_version, "lock_version": receipt.lock_version,
            "watermark_ts": latest.watermark_ts, "checkpoint_digest": receipt.checkpoint_digest,
            "intake": asdict(intake_res.summary),
            "quarantined_shards": list(drift_report.quarantined_shards),
            "downweighted_shards": list(drift_report.downweighted_shards),
            "shard_weights": drift_report.shard_weights,
            "step_applied": step_applied, "effective_lr": round(effective_lr, 6),
            "damper_state": asdict(latest.damper_state),
            "zones": {z: asdict(summaries[z]) for z in sorted(summaries)},
            "racks": {r: asdict(rack_summaries[r]) for r in sorted(rack_summaries)},
            "retention": asdict(retention),
        }

    def retract_shard(self, shard_id: str, reason: str = "late_shard_retraction", expected_lock_version: int | None = None) -> Dict[str, Any]:
        """Retract a late or faulty shard from the active reduction checkpoint."""
        ckpt = self._store.load_active_checkpoint()
        lock_ver = ckpt.lock_version if expected_lock_version is None else expected_lock_version
        updated_red = self._reducer.retract_shard(ckpt.reduction_state, shard_id)
        drift_report = self._drift.evaluate_state(updated_red, ckpt.rule)
        receipt = self._store.record_shard_retraction(
            shard_id=shard_id, expected_lock_version=lock_ver, updated_reduction=updated_red,
            damper_state=ckpt.damper_state, quarantined_shards=drift_report.quarantined_shards, reason=reason,
        )
        summaries = self._reducer.summarize_zones(updated_red)
        rack_summaries = self._reducer.summarize_racks(updated_red)
        return {
            "shard_id": receipt.shard_id, "rule_version": receipt.rule_version, "lock_version": receipt.lock_version,
            "previous_digest": receipt.previous_digest, "new_digest": receipt.new_digest,
            "reason": receipt.reason, "zones": {z: asdict(summaries[z]) for z in sorted(summaries)},
            "racks": {r: asdict(rack_summaries[r]) for r in sorted(rack_summaries)},
        }

    def register_rule(self, rule: CuringCurveRule, activate: bool = True) -> Dict[str, Any]:
        ckpt = self._store.register_rule(rule, activate=activate)
        return {
            "active_rule_version": ckpt.rule.rule_version, "stage_name": ckpt.rule.stage_name,
            "lock_version": ckpt.lock_version, "checkpoint_digest": ckpt.canonical_digest,
        }

    def rollback_version(self, target_rule_version: int, expected_lock_version: int | None = None) -> Dict[str, Any]:
        ckpt = self._store.rollback_to_rule_version(target_rule_version, expected_lock_version)
        return {
            "active_rule_version": ckpt.rule.rule_version, "stage_name": ckpt.rule.stage_name,
            "lock_version": ckpt.lock_version, "watermark_ts": ckpt.watermark_ts,
            "checkpoint_digest": ckpt.canonical_digest, "damper_state": asdict(ckpt.damper_state),
            "accumulators_reset": all(acc.active_count == 0 for acc in ckpt.reduction_state.zone_accumulators.values()),
        }

    def get_state(self) -> Dict[str, Any]:
        ckpt = self._store.load_active_checkpoint()
        summaries = self._reducer.summarize_zones(ckpt.reduction_state)
        rack_summaries = self._reducer.summarize_racks(ckpt.reduction_state)
        return {
            "active_rule_version": ckpt.rule.rule_version, "stage_name": ckpt.rule.stage_name,
            "lock_version": ckpt.lock_version, "watermark_ts": ckpt.watermark_ts,
            "checkpoint_digest": ckpt.canonical_digest, "quarantined_shards": list(ckpt.quarantined_shards),
            "retracted_shards": list(ckpt.reduction_state.retracted_shards),
            "rack_canonical_digest": ckpt.reduction_state.rack_canonical_digest,
            "damper_state": asdict(ckpt.damper_state), "zones": {z: asdict(summaries[z]) for z in sorted(summaries)},
            "racks": {r: asdict(rack_summaries[r]) for r in sorted(rack_summaries)},
        }

    def get_audit(self, limit: int = 30) -> Dict[str, Any]:
        snap = self._store.list_audit_snapshot(limit=limit)
        return {
            "active_rule_version": snap.active_rule_version, "active_lock_version": snap.active_lock_version,
            "journal_mode": snap.journal_mode, "recent_batches": list(snap.recent_batches),
            "recent_retractions": list(snap.recent_retractions), "registered_rules": list(snap.registered_rules),
            "recent_retention": list(snap.recent_retention),
        }

    def run_demo_scenario(self, base_ts: int = 1700000000) -> Dict[str, Any]:
        samples = generate_synthetic_curing_samples(count=36, seed=9901, base_ts=base_ts, include_faults=True)
        samples.append(RackSample("scald-outlier-01", "rack-09", "upper", "shard-scald", base_ts - 45, 74.5, 47.5, 52.0, 58.0))
        batch_out = self.submit_batch("demo-batch-001", samples, watermark_ts=base_ts, apply_step=True)
        parity = self._probe.run_parity_matrix(samples=samples, policy=IntakePolicy(watermark_ts=base_ts))
        return {
            "active_rule_version": batch_out["rule_version"], "watermark_ts": batch_out["watermark_ts"],
            "checkpoint_digest": batch_out["checkpoint_digest"], "active_samples": batch_out["intake"]["active_count"],
            "masked_samples": batch_out["intake"]["masked_count"], "future_fenced_samples": batch_out["intake"]["future_fenced_count"],
            "quarantined_shards": batch_out["quarantined_shards"], "parity_passed": parity.passed,
            "parity_max_abs_delta": parity.max_abs_delta, "damper_state": batch_out["damper_state"],
            "zones": batch_out["zones"], "racks": batch_out["racks"],
            "retention": batch_out["retention"],
        }

    def run_parity_and_faults(self, samples: Sequence[RackSample] | None = None) -> Dict[str, Any]:
        base_ts = 1700000000
        dataset = list(samples) if samples is not None else generate_synthetic_curing_samples(count=36, seed=77, base_ts=base_ts, temp_offset=1e7, include_faults=True)
        parity = self._probe.run_parity_matrix(samples=dataset, policy=IntakePolicy(watermark_ts=base_ts))
        faults = self._probe.run_fault_replay(base_ts=base_ts)
        return {"passed": parity.passed and faults.passed, "parity": asdict(parity), "fault_replay": asdict(faults)}
