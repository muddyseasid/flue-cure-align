"""Public contracts for micro-batch damper gradient accumulation and version-isolated stepping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple


GRAD_SCALE: int = 10**9
DAMPER_MIN_PCT: float = 5.0
DAMPER_MAX_PCT: float = 95.0
FAN_OFFSET_MIN_HZ: float = -10.0
FAN_OFFSET_MAX_HZ: float = 10.0


@dataclass(frozen=True)
class DamperOptimizerConfig:
    """Hyperparameters for damper opening and exhaust humidity gradient stepping."""

    base_lr: float = 0.35
    lr_decay: float = 0.08
    max_grad_norm: float = 2.5
    dry_gain: float = 0.6
    wet_gain: float = 0.8
    loss_gain: float = 0.5


@dataclass(frozen=True)
class DamperControlState:
    """Current physical actuator targets and generational rule version."""

    rule_version: int
    step_index: int = 0
    intake_damper_pct: float = 45.0
    exhaust_damper_pct: float = 40.0
    fan_hz_offset: float = 0.0


@dataclass(frozen=True)
class DamperGradAccumulator:
    """Exact fixed-point micro-batch gradient accumulator isolated by rule version."""

    rule_version: int
    micro_batch_count: int = 0
    sample_count: int = 0
    sum_intake_grad_q: int = 0
    sum_exhaust_grad_q: int = 0
    sum_fan_grad_q: int = 0

    @property
    def is_empty(self) -> bool:
        return self.sample_count == 0


@dataclass(frozen=True)
class DamperStepOutcome:
    """Result of applying one clipped, decayed damper gradient step."""

    new_state: DamperControlState
    cleared_accumulator: DamperGradAccumulator
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    applied_step: bool
    mean_gradients: Tuple[float, float, float]
    zone_contributions: Dict[str, int]
