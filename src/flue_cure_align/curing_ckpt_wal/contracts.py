"""Public contracts for SQLite WAL rule-version, checkpoint, and retraction store."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from flue_cure_align.damper_grad_step.contracts import DamperControlState
from flue_cure_align.flue_zone_reduce.contracts import (
    RetentionMode,
    ZoneReductionState,
)
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule


class OptimisticLockConflictError(RuntimeError):
    """Raised when a WAL write fails optimistic lock version validation."""


class RuleNotFoundError(LookupError):
    """Raised when a requested curing rule version does not exist in WAL storage."""


@dataclass(frozen=True)
class ActiveCheckpointRecord:
    """Hydrated active checkpoint paired with its lock version and active rule."""

    rule: CuringCurveRule
    lock_version: int
    watermark_ts: int
    reduction_state: ZoneReductionState
    damper_state: DamperControlState
    quarantined_shards: Tuple[str, ...] = field(default_factory=tuple)
    canonical_digest: str = ""


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Confirmation returned after committing or replaying a curing batch."""

    batch_key: str
    rule_version: int
    lock_version: int
    checkpoint_digest: str
    replayed: bool
    active_samples: int
    masked_samples: int


@dataclass(frozen=True)
class RetractionReceipt:
    """Confirmation recorded when a late or faulty shard is retracted from checkpoint."""

    shard_id: str
    rule_version: int
    lock_version: int
    previous_digest: str
    new_digest: str
    reason: str


@dataclass(frozen=True)
class RetentionRecord:
    """Persisted retention adjudication receipt with its proof digest."""

    decision_id: int
    rule_version: int
    watermark_ts: int
    mode: RetentionMode
    cells_before: int
    cells_after: int
    shards_retained: Tuple[str, ...]
    shards_compacted: Tuple[str, ...]
    zone_digest_before: str
    zone_digest_after: str
    rack_digest_before: str
    rack_digest_after: str
    reason: str
    proof_digest: str
    recorded_ts: int


@dataclass(frozen=True)
class AuditSnapshot:
    """Bounded audit view over committed batches, retractions, retention, and rules."""

    active_rule_version: int
    active_lock_version: int
    journal_mode: str
    recent_batches: Tuple[dict, ...]
    recent_retractions: Tuple[dict, ...]
    registered_rules: Tuple[dict, ...]
    recent_retention: Tuple[dict, ...] = field(default_factory=tuple)
