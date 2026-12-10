"""Unit tests for cure_parity_probe six-mode parity matrix, fault replay, and benchmarks."""

from __future__ import annotations

import unittest

from flue_cure_align.barn_rack_intake import IntakePolicy
from flue_cure_align.cure_parity_probe import (
    CureParityProbeService,
    generate_synthetic_curing_samples,
)


class TestCureParityProbe(unittest.TestCase):
    """Verifies six-mode batch parity, large-offset invariance, fault replay, and memory bounds."""

    def setUp(self) -> None:
        self.probe = CureParityProbeService()

    def test_six_mode_parity_matrix_achieves_zero_delta(self) -> None:
        base_ts = 1700000000
        samples = generate_synthetic_curing_samples(
            count=24, seed=42, base_ts=base_ts, include_faults=True
        )
        report = self.probe.run_parity_matrix(
            samples=samples,
            policy=IntakePolicy(watermark_ts=base_ts),
            micro_batch_size=4,
        )
        self.assertTrue(report.passed)
        self.assertTrue(report.all_digests_match)
        self.assertLessEqual(report.max_abs_delta, 1e-12)
        self.assertEqual(
            set(report.mode_deltas.keys()),
            {"full", "single", "micro", "shuffled", "sharded", "padded"},
        )

    def test_parity_matrix_holds_under_large_temperature_offset(self) -> None:
        base_ts = 1700000000
        samples = generate_synthetic_curing_samples(
            count=18, seed=101, base_ts=base_ts, temp_offset=1e8, include_faults=False
        )
        report = self.probe.run_parity_matrix(
            samples=samples,
            policy=IntakePolicy(watermark_ts=base_ts),
            micro_batch_size=3,
        )
        self.assertTrue(report.passed)
        self.assertLessEqual(report.max_abs_delta, 1e-12)

    def test_fault_replay_verifies_idempotency_retraction_lock_and_rollback(self) -> None:
        report = self.probe.run_fault_replay()
        self.assertTrue(report.idempotent_replay_ok)
        self.assertTrue(report.retraction_exact_recovery_ok)
        self.assertTrue(report.optimistic_lock_rejected_ok)
        self.assertTrue(report.version_rollback_isolated_ok)
        self.assertTrue(report.passed)

    def test_streaming_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.probe.run_streaming_benchmark(total_items=240, batches=6)
        self.assertEqual(bench.total_items, 240)
        self.assertEqual(bench.batches, 6)
        self.assertGreater(bench.throughput_items_per_sec, 0.0)
        self.assertGreaterEqual(bench.p95_batch_ms, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertTrue(bench.bounded_memory_ok)

    def test_synthetic_generator_is_deterministic_by_seed(self) -> None:
        first = generate_synthetic_curing_samples(count=12, seed=7, include_faults=True)
        second = generate_synthetic_curing_samples(count=12, seed=7, include_faults=True)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 15)

    def test_parity_matrix_handles_empty_active_window_gracefully(self) -> None:
        base_ts = 1700000000
        samples = generate_synthetic_curing_samples(count=6, seed=9, base_ts=base_ts)
        # Watermark earlier than all samples fences every sample out cleanly
        report = self.probe.run_parity_matrix(
            samples=samples,
            policy=IntakePolicy(watermark_ts=base_ts - 10000),
            micro_batch_size=2,
        )
        self.assertTrue(report.passed)
        self.assertEqual(report.max_abs_delta, 0.0)


if __name__ == "__main__":
    unittest.main()
