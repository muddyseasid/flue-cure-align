"""Multi-mode parity verifier, fault-replay harness, and tracemalloc streaming benchmark."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Dict, List, Sequence

from flue_cure_align.barn_rack_intake.contracts import IntakePolicy, RackSample, VALID_ZONES
from flue_cure_align.barn_rack_intake.service import BarnRackIntakeService
from flue_cure_align.cure_parity_probe.contracts import (
    FaultReplayReport,
    ModeExecutionSnapshot,
    ParityMatrixReport,
    StreamingBenchmarkReport,
)
from flue_cure_align.curing_ckpt_wal.contracts import OptimisticLockConflictError
from flue_cure_align.curing_ckpt_wal.service import CuringCheckpointWalStore, default_curing_rule
from flue_cure_align.damper_grad_step.service import DamperGradStepService
from flue_cure_align.flue_zone_reduce.contracts import RuleVersionMismatchError
from flue_cure_align.flue_zone_reduce.service import FlueZoneReduceService
from flue_cure_align.leaf_moisture_scale.service import LeafMoistureScaleService
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule
from flue_cure_align.scald_drift_gate.service import ScaldDriftGateService


def generate_synthetic_curing_samples(
    count: int = 48, seed: int = 42, base_ts: int = 1700000000,
    temp_offset: float = 0.0, include_faults: bool = False,
) -> List[RackSample]:
    """Generate deterministic tobacco flue-curing rack samples across zones and shards."""
    rng = random.Random(seed)
    shards = ("shard-a", "shard-b", "shard-c", "shard-d")
    zone_bias = {"upper": 1.1, "middle": 0.0, "lower": -0.9}
    samples: List[RackSample] = []
    for idx in range(count):
        zone = VALID_ZONES[idx % len(VALID_ZONES)]
        bias = zone_bias[zone]
        dry = temp_offset + 41.8 + bias + rng.uniform(-0.8, 0.8)
        wet = temp_offset + 36.8 + bias * 0.5 + rng.uniform(-0.5, 0.5)
        prev_m = 74.0 - (idx % 12) * 1.1
        curr_m = max(10.0, prev_m - (1.75 + rng.uniform(-0.25, 0.35)))
        samples.append(
            RackSample(
                sample_id=f"s-{idx:05d}", rack_id=f"rack-{(idx % 9) + 1:02d}",
                zone=zone, shard_id=shards[idx % len(shards)], event_ts=base_ts - ((count - idx) * 15),
                dry_bulb_c=round(dry, 6), wet_bulb_c=round(wet, 6),
                leaf_moisture_pct=round(curr_m, 6), prev_moisture_pct=round(prev_m, 6),
            )
        )
    if include_faults:
        samples.extend([
            RackSample("pad-001", "rack-00", "upper", "shard-a", base_ts - 20, 99.0, 88.0, 50.0, 60.0, is_padding=True),
            RackSample("fault-probe-001", "rack-02", "middle", "shard-b", base_ts - 30, -99.9, -99.9, 45.0, 46.0, probe_ok=False),
            RackSample("future-leak-001", "rack-03", "lower", "shard-c", base_ts + 900, 65.0, 48.0, 30.0, 40.0),
        ])
    return samples


class CureParityProbeService:
    """Executes six-mode batch parity checks, fault replays, and streaming benchmarks."""

    def __init__(self) -> None:
        self._intake = BarnRackIntakeService()
        self._scaler = LeafMoistureScaleService()
        self._reducer = FlueZoneReduceService()
        self._drift = ScaldDriftGateService()
        self._damper = DamperGradStepService()

    def _run_partitioned_mode(
        self, mode: str, partitions: Sequence[Sequence[RackSample]],
        policy: IntakePolicy, rule: CuringCurveRule,
    ) -> ModeExecutionSnapshot:
        intake_chunks = [self._intake.ingest_batch(part, policy) for part in partitions]
        merged_bundles = self._scaler.merge_zone_maps(
            [self._scaler.accumulate_zone_moments(chunk.records) for chunk in intake_chunks]
        )
        final_stats = self._scaler.finalize_all_stats(merged_bundles)
        reduction_states = []
        grad_acc = self._damper.empty_accumulator(rule.rule_version)
        for chunk in intake_chunks:
            scaled = self._scaler.transform_records(chunk.records, bundles=merged_bundles)
            red = self._reducer.reduce_records(scaled.records, rule_version=rule.rule_version)
            reduction_states.append(red)
            grad_acc = self._damper.accumulate_reduction(grad_acc, red, rule)
        merged_red = self._reducer.merge_many(reduction_states, rule_version=rule.rule_version)
        summaries = self._reducer.summarize_zones(merged_red)
        rack_summaries = self._reducer.summarize_racks(merged_red)
        drift_report = self._drift.evaluate_state(merged_red, rule)
        step_out = self._damper.apply_step(self._damper.initial_state(rule.rule_version), grad_acc, drift_report)
        return ModeExecutionSnapshot(
            mode=mode, canonical_digest=merged_red.canonical_digest,
            active_count=sum(s.active_count for s in summaries.values()),
            zone_mean_loss={z: summaries[z].mean_loss_rate for z in VALID_ZONES},
            zone_mean_dry={z: summaries[z].mean_dry_bulb_c for z in VALID_ZONES},
            zone_dry_std={z: final_stats[z]["dry_bulb"].std for z in VALID_ZONES},
            shard_weights=dict(drift_report.shard_weights),
            damper_triplet=(step_out.new_state.intake_damper_pct, step_out.new_state.exhaust_damper_pct, step_out.new_state.fan_hz_offset),
            rack_digest=merged_red.rack_canonical_digest,
            rack_mean_loss={k: v.mean_loss_rate for k, v in rack_summaries.items()},
        )

    @staticmethod
    def _compare_snapshots(ref: ModeExecutionSnapshot, cand: ModeExecutionSnapshot) -> float:
        deltas: List[float] = []
        for z in VALID_ZONES:
            deltas.extend([
                abs(ref.zone_mean_loss[z] - cand.zone_mean_loss[z]),
                abs(ref.zone_mean_dry[z] - cand.zone_mean_dry[z]),
                abs(ref.zone_dry_std[z] - cand.zone_dry_std[z]),
            ])
        for sid in set(ref.shard_weights) | set(cand.shard_weights):
            deltas.append(abs(ref.shard_weights.get(sid, 0.0) - cand.shard_weights.get(sid, 0.0)))
        deltas.extend(abs(a - b) for a, b in zip(ref.damper_triplet, cand.damper_triplet))
        for key in set(ref.rack_mean_loss) | set(cand.rack_mean_loss):
            deltas.append(abs(ref.rack_mean_loss.get(key, 0.0) - cand.rack_mean_loss.get(key, 0.0)))
        return max(deltas) if deltas else 0.0

    def run_parity_matrix(
        self, samples: Sequence[RackSample], policy: IntakePolicy,
        rule: CuringCurveRule | None = None, micro_batch_size: int = 4, tolerance: float = 1e-12,
    ) -> ParityMatrixReport:
        """Compare single, micro, full, shuffled, sharded, and padded executions."""
        active_rule = rule or default_curing_rule(1)
        base_list = list(samples)
        shuffled_list = list(base_list)
        random.Random(2026).shuffle(shuffled_list)
        shard_groups: Dict[str, List[RackSample]] = {}
        for item in base_list:
            shard_groups.setdefault(item.shard_id, []).append(item)
        padded_list = base_list + [
            RackSample("decoy-pad-1", "rack-pad", "upper", "shard-a", policy.watermark_ts - 10, 95.0, 80.0, 40.0, 50.0, is_padding=True),
            RackSample("decoy-off-1", "rack-off", "middle", "shard-b", policy.watermark_ts - 5, 77.0, 60.0, 35.0, 45.0, is_active=False),
            RackSample("decoy-fut-1", "rack-fut", "lower", "shard-c", policy.watermark_ts + 600, 85.0, 55.0, 20.0, 30.0),
        ]
        step = max(1, micro_batch_size)
        modes: Dict[str, Sequence[Sequence[RackSample]]] = {
            "full": [base_list],
            "single": [[s] for s in base_list],
            "micro": [base_list[i : i + step] for i in range(0, len(base_list), step)],
            "shuffled": [shuffled_list],
            "sharded": [shard_groups[k] for k in sorted(shard_groups)],
            "padded": [padded_list],
        }
        snaps = {name: self._run_partitioned_mode(name, parts, policy, active_rule) for name, parts in modes.items()}
        ref = snaps["full"]
        mode_deltas = {name: self._compare_snapshots(ref, snap) for name, snap in snaps.items()}
        mode_digests = {name: snap.canonical_digest for name, snap in snaps.items()}
        mode_rack_digests = {name: snap.rack_digest for name, snap in snaps.items()}
        max_delta = max(mode_deltas.values()) if mode_deltas else 0.0
        digests_match = all(d == ref.canonical_digest for d in mode_digests.values())
        rack_digests_match = all(d == ref.rack_digest for d in mode_rack_digests.values())
        return ParityMatrixReport(
            reference_mode="full", reference_digest=ref.canonical_digest, max_abs_delta=max_delta,
            tolerance=tolerance, all_digests_match=digests_match,
            passed=(max_delta <= tolerance and digests_match and rack_digests_match),
            mode_deltas=mode_deltas, mode_digests=mode_digests,
            all_rack_digests_match=rack_digests_match,
            reference_rack_digest=ref.rack_digest, mode_rack_digests=mode_rack_digests,
        )

    def run_fault_replay(self, base_ts: int = 1700000000) -> FaultReplayReport:
        """Verify WAL idempotency, late-shard retraction, optimistic locking, and rollback."""
        store = CuringCheckpointWalStore(":memory:")
        try:
            policy = IntakePolicy(watermark_ts=base_ts)
            samples_a = generate_synthetic_curing_samples(12, seed=11, base_ts=base_ts)
            late_samples = [
                RackSample(f"late-{i}", f"rack-late-{i}", VALID_ZONES[i % 3], "shard-late", base_ts - 120, 44.2 + i * 0.1, 38.0, 62.0, 64.0)
                for i in range(6)
            ]
            ckpt0 = store.load_active_checkpoint()
            intake_a = self._intake.ingest_batch(samples_a, policy)
            red_a = self._reducer.reduce_records(self._scaler.transform_records(intake_a.records).records, ckpt0.rule.rule_version)
            drift_a = self._drift.evaluate_state(red_a, ckpt0.rule)
            grad_a = self._damper.accumulate_reduction(self._damper.empty_accumulator(ckpt0.rule.rule_version), red_a, ckpt0.rule)
            step_a = self._damper.apply_step(ckpt0.damper_state, grad_a, drift_a)

            r1 = store.commit_batch_checkpoint("fault-b1", ckpt0.lock_version, base_ts, red_a, step_a.new_state, intake_a.summary.active_count, intake_a.summary.masked_count, drift_a.quarantined_shards)
            r_dup = store.commit_batch_checkpoint("fault-b1", ckpt0.lock_version, base_ts, red_a, step_a.new_state, intake_a.summary.active_count, intake_a.summary.masked_count, drift_a.quarantined_shards)
            idempotent_ok = (not r1.replayed) and r_dup.replayed and r_dup.checkpoint_digest == r1.checkpoint_digest

            lock_rejected_ok = False
            try:
                store.commit_batch_checkpoint("fault-stale", ckpt0.lock_version, base_ts, red_a, step_a.new_state, 1, 0, ())
            except OptimisticLockConflictError:
                lock_rejected_ok = True

            ckpt1 = store.load_active_checkpoint()
            intake_late = self._intake.ingest_batch(late_samples, policy)
            red_late = self._reducer.reduce_records(self._scaler.transform_records(intake_late.records).records, ckpt1.rule.rule_version)
            store.commit_batch_checkpoint("fault-b2", ckpt1.lock_version, base_ts, self._reducer.merge_states(ckpt1.reduction_state, red_late), ckpt1.damper_state, intake_late.summary.active_count, intake_late.summary.masked_count, ())
            ckpt2 = store.load_active_checkpoint()
            ret_receipt = store.record_shard_retraction("shard-late", ckpt2.lock_version, self._reducer.retract_shard(ckpt2.reduction_state, "shard-late"), ckpt2.damper_state, ())
            retraction_ok = ret_receipt.new_digest == r1.checkpoint_digest

            ckpt_v2 = store.register_rule(CuringCurveRule(2, "color_fixing_v2", 52.0, 39.0, 2.4), activate=True)
            cross_blocked = False
            try:
                self._reducer.merge_states(ckpt_v2.reduction_state, red_a)
            except RuleVersionMismatchError:
                cross_blocked = True
            ckpt_back = store.rollback_to_rule_version(1)
            rollback_isolated = (
                cross_blocked and ckpt_back.rule.rule_version == 1 and ckpt_back.damper_state.step_index == 0
                and all(acc.active_count == 0 for acc in ckpt_back.reduction_state.zone_accumulators.values())
            )
            archive_ok, recent_retract_ok, retention_ok = self._run_archive_restart_probe(base_ts)
            return FaultReplayReport(
                idempotent_replay_ok=idempotent_ok, retraction_exact_recovery_ok=retraction_ok,
                optimistic_lock_rejected_ok=lock_rejected_ok, version_rollback_isolated_ok=rollback_isolated,
                passed=all((idempotent_ok, retraction_ok, lock_rejected_ok, rollback_isolated,
                            archive_ok, recent_retract_ok, retention_ok)),
                details={"initial_digest": r1.checkpoint_digest, "post_retraction_digest": ret_receipt.new_digest, "post_rollback_rule_version": str(ckpt_back.rule.rule_version)},
                archive_restart_ok=archive_ok, recent_retraction_after_restart_ok=recent_retract_ok,
                retention_equivalence_ok=retention_ok,
            )
        finally:
            store.close()

    def _run_archive_restart_probe(self, base_ts: int) -> tuple[bool, bool, bool]:
        """Verify file-backed restart durability, recent retraction, and retention equivalence."""
        import os
        import tempfile

        policy = IntakePolicy(watermark_ts=base_ts)
        rule = default_curing_rule(1)
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "archive-restart.db")
            first = CuringCheckpointWalStore(db_path)
            try:
                samples = generate_synthetic_curing_samples(15, seed=211, base_ts=base_ts)
                late = [
                    RackSample(f"late-{i}", f"rack-late-{i}", VALID_ZONES[i % 3], "shard-recent",
                               base_ts - 60, 44.0 + i * 0.2, 38.1, 61.0, 63.0)
                    for i in range(5)
                ]
                intake = self._intake.ingest_batch(samples + late, policy)
                red = self._reducer.reduce_records(
                    self._scaler.transform_records(intake.records).records, rule.rule_version
                )
                ckpt = first.load_active_checkpoint()
                first.commit_batch_checkpoint(
                    "archive-b1", ckpt.lock_version, base_ts, red, ckpt.damper_state,
                    intake.summary.active_count, intake.summary.masked_count, (),
                )
                pre_digest = first.load_active_checkpoint().canonical_digest
                pre_rack_digest = first.load_active_checkpoint().reduction_state.rack_canonical_digest
            finally:
                first.close()

            second = CuringCheckpointWalStore(db_path)
            try:
                restored = second.load_active_checkpoint()
                archive_ok = (
                    restored.canonical_digest == pre_digest
                    and restored.reduction_state.rack_canonical_digest == pre_rack_digest
                )
                retracted = self._reducer.retract_shard(restored.reduction_state, "shard-recent")
                receipt = second.record_shard_retraction(
                    "shard-recent", restored.lock_version, retracted, restored.damper_state, ()
                )
                remaining = second.load_active_checkpoint()
                recent_retract_ok = (
                    "shard-recent" not in {sid for (sid, _z) in remaining.reduction_state.shard_contributions}
                    and not any(k[2] == "shard-recent" for k in remaining.reduction_state.rack_contributions)
                    and receipt.new_digest == remaining.canonical_digest
                )
                retention_ok = self._check_retention_equivalence(remaining, base_ts)
            finally:
                second.close()
        return archive_ok, recent_retract_ok, retention_ok

    def _check_retention_equivalence(self, ckpt, base_ts: int) -> bool:
        """Compacted retention must preserve zone and rack totals byte-for-byte."""
        from flue_cure_align.flue_zone_reduce.contracts import RetentionPolicy

        state = ckpt.reduction_state
        tight = RetentionPolicy(
            enabled=True, full_retention_max_cells=2, recent_lookback_s=3600, min_retained_shards=1
        )
        compacted, decision = self._reducer.adjudicate_retention(state, base_ts, tight)
        before = self._reducer.summarize_racks(state)
        after = self._reducer.summarize_racks(compacted)
        totals_match = all(
            before[k].active_count == after[k].active_count
            and before[k].total_loss_rate == after[k].total_loss_rate
            for k in before
        )
        zone_match = compacted.canonical_digest == state.canonical_digest
        decision_ok = decision.proof_digest != "" and decision.zone_digest_before == decision.zone_digest_after
        return bool(totals_match and zone_match and decision_ok)

    def run_streaming_benchmark(self, total_items: int = 800, batches: int = 10, base_ts: int = 1700000000) -> StreamingBenchmarkReport:
        """Measure streaming throughput, P95 latency, and tracemalloc O(N) peak memory."""
        safe_batches = max(1, batches)
        per_batch = max(1, total_items // safe_batches)
        actual_items = per_batch * safe_batches
        policy, rule = IntakePolicy(watermark_ts=base_ts, max_chunk_size=per_batch), default_curing_rule(1)
        latencies_ms: List[float] = []
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        tracemalloc.reset_peak()
        start_total = time.perf_counter()
        merged_red = self._reducer.reduce_records([], rule.rule_version)
        for batch_idx in range(safe_batches):
            t0 = time.perf_counter()
            samples = generate_synthetic_curing_samples(count=per_batch, seed=100 + batch_idx, base_ts=base_ts)
            for chunk in self._intake.iter_streaming_chunks(samples, policy):
                red = self._reducer.reduce_records(self._scaler.transform_records(chunk.records).records, rule.rule_version)
                merged_red = self._reducer.merge_states(merged_red, red)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        self._drift.evaluate_state(merged_red, rule)
        self._reducer.summarize_racks(merged_red)
        elapsed_ms = max(0.001, (time.perf_counter() - start_total) * 1000.0)
        _cur, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()
        sorted_lat = sorted(latencies_ms)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))]
        return StreamingBenchmarkReport(
            total_items=actual_items, batches=safe_batches, elapsed_ms=round(elapsed_ms, 3),
            throughput_items_per_sec=round(actual_items / (elapsed_ms / 1000.0), 2),
            p95_batch_ms=round(p95_ms, 3), peak_memory_kb=round(peak_bytes / 1024.0, 2),
            bytes_per_item=round(peak_bytes / max(1, actual_items), 2),
            bounded_memory_ok=(peak_bytes < max(2 * 1024 * 1024, actual_items * 4096)),
        )
