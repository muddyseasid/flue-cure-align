"""Damper control gradient micro-batch accumulation, clipping, LR decay, and version isolation."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN
import math
from typing import Dict, Iterable, Mapping

from flue_cure_align.damper_grad_step.contracts import (
    DAMPER_MAX_PCT,
    DAMPER_MIN_PCT,
    DamperControlState,
    DamperGradAccumulator,
    DamperOptimizerConfig,
    DamperStepOutcome,
    FAN_OFFSET_MAX_HZ,
    FAN_OFFSET_MIN_HZ,
    GRAD_SCALE,
)
from flue_cure_align.flue_zone_reduce.contracts import (
    FIXED_SCALE,
    RuleVersionMismatchError,
    ZoneReductionState,
)
from flue_cure_align.scald_drift_gate.contracts import CuringCurveRule, DriftGateReport


def _scale_int(value: float) -> int:
    dec = Decimal(f"{value:.12f}") * GRAD_SCALE
    return int(dec.to_integral_value(rounding=ROUND_HALF_EVEN))


def _clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def _mul_gain_q(err_q: int, gain: float) -> int:
    gain_dec = Decimal(f"{gain:.12f}")
    return int((Decimal(err_q) * gain_dec).to_integral_value(rounding=ROUND_HALF_EVEN))


class DamperGradStepService:
    """Exact fixed-point micro-batch gradient accumulator and clipped damper stepper."""

    def __init__(self, config: DamperOptimizerConfig | None = None) -> None:
        self._config = config or DamperOptimizerConfig()

    @property
    def config(self) -> DamperOptimizerConfig:
        return self._config

    def initial_state(self, rule_version: int) -> DamperControlState:
        """Create a default damper control state bound to a rule version."""
        return DamperControlState(rule_version=rule_version)

    def empty_accumulator(self, rule_version: int) -> DamperGradAccumulator:
        """Create an empty gradient accumulator bound to a rule version."""
        return DamperGradAccumulator(rule_version=rule_version)

    def reset_for_version(
        self,
        previous_state: DamperControlState,
        new_rule_version: int,
        preserve_actuators: bool = True,
    ) -> tuple[DamperControlState, DamperGradAccumulator]:
        """Transition to a new rule generation while strictly discarding stale accumulators."""
        if preserve_actuators:
            next_state = DamperControlState(
                rule_version=new_rule_version,
                step_index=0,
                intake_damper_pct=previous_state.intake_damper_pct,
                exhaust_damper_pct=previous_state.exhaust_damper_pct,
                fan_hz_offset=previous_state.fan_hz_offset,
            )
        else:
            next_state = DamperControlState(rule_version=new_rule_version)
        return next_state, DamperGradAccumulator(rule_version=new_rule_version)

    def accumulate_reduction(
        self,
        accumulator: DamperGradAccumulator,
        reduction_state: ZoneReductionState,
        rule: CuringCurveRule,
        shard_weights: Mapping[str, float] | None = None,
    ) -> DamperGradAccumulator:
        """Accumulate exact fixed-point gradients from a micro-batch or full-batch reduction."""
        if accumulator.rule_version != rule.rule_version:
            raise RuleVersionMismatchError(
                f"Accumulator v{accumulator.rule_version} != rule v{rule.rule_version}"
            )
        if reduction_state.rule_version != rule.rule_version:
            raise RuleVersionMismatchError(
                f"Reduction v{reduction_state.rule_version} != rule v{rule.rule_version}"
            )

        target_dry_q = _scale_int(rule.target_dry_c)
        target_wet_q = _scale_int(rule.target_wet_c)
        target_loss_q = _scale_int(rule.target_loss_rate)

        delta_samples = 0
        intake_q = 0
        exhaust_q = 0
        fan_q = 0

        if shard_weights is None:
            for zone_name in sorted(reduction_state.zone_accumulators.keys()):
                z_acc = reduction_state.zone_accumulators[zone_name]
                if z_acc.active_count == 0:
                    continue
                delta_samples += z_acc.active_count
                dry_err_q = z_acc.sum_dry_bulb_q - z_acc.active_count * target_dry_q
                wet_err_q = z_acc.sum_wet_bulb_q - z_acc.active_count * target_wet_q
                loss_err_q = z_acc.sum_loss_rate_q - z_acc.active_count * target_loss_q

                intake_q += _mul_gain_q(dry_err_q, self._config.dry_gain) + _mul_gain_q(
                    loss_err_q, self._config.loss_gain
                )
                exhaust_q += _mul_gain_q(wet_err_q, self._config.wet_gain) - _mul_gain_q(
                    loss_err_q, self._config.loss_gain
                )
                fan_q += _mul_gain_q(dry_err_q - wet_err_q, 0.25)
        else:
            for (shard_id, _zone_name), contrib in sorted(
                reduction_state.shard_contributions.items()
            ):
                if contrib.active_count == 0:
                    continue
                weight = float(shard_weights.get(shard_id, 0.0))
                if weight <= 0.0:
                    continue
                delta_samples += contrib.active_count
                dry_err_q = contrib.sum_dry_bulb_q - contrib.active_count * target_dry_q
                wet_err_q = contrib.sum_wet_bulb_q - contrib.active_count * target_wet_q
                loss_err_q = contrib.sum_loss_rate_q - contrib.active_count * target_loss_q

                intake_q += _mul_gain_q(
                    dry_err_q, self._config.dry_gain * weight
                ) + _mul_gain_q(loss_err_q, self._config.loss_gain * weight)
                exhaust_q += _mul_gain_q(
                    wet_err_q, self._config.wet_gain * weight
                ) - _mul_gain_q(loss_err_q, self._config.loss_gain * weight)
                fan_q += _mul_gain_q(dry_err_q - wet_err_q, 0.25 * weight)

        if delta_samples == 0:
            return accumulator

        return DamperGradAccumulator(
            rule_version=accumulator.rule_version,
            micro_batch_count=accumulator.micro_batch_count + 1,
            sample_count=accumulator.sample_count + delta_samples,
            sum_intake_grad_q=accumulator.sum_intake_grad_q + intake_q,
            sum_exhaust_grad_q=accumulator.sum_exhaust_grad_q + exhaust_q,
            sum_fan_grad_q=accumulator.sum_fan_grad_q + fan_q,
        )

    def merge_accumulators(
        self,
        accumulators: Iterable[DamperGradAccumulator],
        rule_version: int,
    ) -> DamperGradAccumulator:
        """Merge micro-batch gradient accumulators from parallel shards."""
        merged = DamperGradAccumulator(rule_version=rule_version)
        for item in accumulators:
            if item.rule_version != rule_version:
                raise RuleVersionMismatchError(
                    f"Cannot merge gradient accumulator v{item.rule_version} into v{rule_version}"
                )
            merged = DamperGradAccumulator(
                rule_version=rule_version,
                micro_batch_count=merged.micro_batch_count + item.micro_batch_count,
                sample_count=merged.sample_count + item.sample_count,
                sum_intake_grad_q=merged.sum_intake_grad_q + item.sum_intake_grad_q,
                sum_exhaust_grad_q=merged.sum_exhaust_grad_q + item.sum_exhaust_grad_q,
                sum_fan_grad_q=merged.sum_fan_grad_q + item.sum_fan_grad_q,
            )
        return merged

    def apply_step(
        self,
        state: DamperControlState,
        accumulator: DamperGradAccumulator,
        drift_report: DriftGateReport | None = None,
    ) -> DamperStepOutcome:
        """Apply L2-clipped gradient descent with step-decayed LR to damper parameters."""
        if state.rule_version != accumulator.rule_version:
            raise RuleVersionMismatchError(
                f"Control state v{state.rule_version} != accumulator v{accumulator.rule_version}"
            )
        if drift_report is not None and drift_report.rule_version != state.rule_version:
            raise RuleVersionMismatchError(
                f"Drift report v{drift_report.rule_version} != state v{state.rule_version}"
            )

        effective_lr = self._config.base_lr / (
            1.0 + self._config.lr_decay * state.step_index
        )
        cleared = DamperGradAccumulator(rule_version=state.rule_version)

        if accumulator.sample_count == 0 or (
            drift_report is not None and drift_report.all_quarantined
        ):
            return DamperStepOutcome(
                new_state=state,
                cleared_accumulator=cleared,
                effective_lr=effective_lr,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                applied_step=False,
                mean_gradients=(0.0, 0.0, 0.0),
                zone_contributions={"samples": accumulator.sample_count},
            )

        denom = Decimal(accumulator.sample_count) * Decimal(FIXED_SCALE)
        g_intake = float(Decimal(accumulator.sum_intake_grad_q) / denom)
        g_exhaust = float(Decimal(accumulator.sum_exhaust_grad_q) / denom)
        g_fan = float(Decimal(accumulator.sum_fan_grad_q) / denom)

        raw_norm = math.sqrt(g_intake * g_intake + g_exhaust * g_exhaust + g_fan * g_fan)
        was_clipped = raw_norm > self._config.max_grad_norm and raw_norm > 0.0
        if was_clipped:
            scale = self._config.max_grad_norm / raw_norm
            g_intake *= scale
            g_exhaust *= scale
            g_fan *= scale
            clipped_norm = self._config.max_grad_norm
        else:
            clipped_norm = raw_norm

        next_intake = _clamp(
            state.intake_damper_pct - effective_lr * g_intake,
            DAMPER_MIN_PCT,
            DAMPER_MAX_PCT,
        )
        next_exhaust = _clamp(
            state.exhaust_damper_pct - effective_lr * g_exhaust,
            DAMPER_MIN_PCT,
            DAMPER_MAX_PCT,
        )
        next_fan = _clamp(
            state.fan_hz_offset - effective_lr * g_fan,
            FAN_OFFSET_MIN_HZ,
            FAN_OFFSET_MAX_HZ,
        )

        new_state = DamperControlState(
            rule_version=state.rule_version,
            step_index=state.step_index + 1,
            intake_damper_pct=next_intake,
            exhaust_damper_pct=next_exhaust,
            fan_hz_offset=next_fan,
        )
        zone_info: Dict[str, int] = {
            "samples": accumulator.sample_count,
            "micro_batches": accumulator.micro_batch_count,
        }
        return DamperStepOutcome(
            new_state=new_state,
            cleared_accumulator=cleared,
            effective_lr=effective_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            applied_step=True,
            mean_gradients=(g_intake, g_exhaust, g_fan),
            zone_contributions=zone_info,
        )
