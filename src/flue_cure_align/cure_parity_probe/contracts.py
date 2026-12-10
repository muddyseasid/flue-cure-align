"""Public contracts for multi-mode curing alignment parity probes and streaming benchmarks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class ModeExecutionSnapshot:
    """Numerical snapshot emitted by one execution mode in the parity matrix."""

    mode: str
    canonical_digest: str
    active_count: int
    zone_mean_loss: Dict[str, float]
    zone_mean_dry: Dict[str, float]
    zone_dry_std: Dict[str, float]
    shard_weights: Dict[str, float]
    damper_triplet: Tuple[float, float, float]
    rack_digest: str = ""
    rack_mean_loss: Dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ParityMatrixReport:
    """Comparison summary across single, micro, full, shuffled, sharded, and padded runs."""

    reference_mode: str
    reference_digest: str
    max_abs_delta: float
    tolerance: float
    all_digests_match: bool
    passed: bool
    mode_deltas: Dict[str, float] = field(default_factory=dict)
    mode_digests: Dict[str, str] = field(default_factory=dict)
    all_rack_digests_match: bool = True
    reference_rack_digest: str = ""
    mode_rack_digests: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class FaultReplayReport:
    """Verification report covering idempotent replay, retraction, locking, and rollback."""

    idempotent_replay_ok: bool
    retraction_exact_recovery_ok: bool
    optimistic_lock_rejected_ok: bool
    version_rollback_isolated_ok: bool
    passed: bool
    details: Dict[str, str] = field(default_factory=dict)
    archive_restart_ok: bool = True
    recent_retraction_after_restart_ok: bool = True
    retention_equivalence_ok: bool = True


@dataclass(frozen=True)
class StreamingBenchmarkReport:
    """Throughput, P95 latency, and tracemalloc peak memory metrics."""

    total_items: int
    batches: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_batch_ms: float
    peak_memory_kb: float
    bytes_per_item: float
    bounded_memory_ok: bool
