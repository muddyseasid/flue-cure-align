"""Unit tests for scald_drift_gate thermal drift detection and overflow-safe trust weights."""

from __future__ import annotations

import math
import unittest

from flue_cure_align.flue_zone_reduce import FlueZoneReduceService, RuleVersionMismatchError
from flue_cure_align.leaf_moisture_scale import ScaledRackRecord
from flue_cure_align.scald_drift_gate import (
    CuringCurveRule,
    DriftAlertKind,
    ScaldDriftGateService,
    ShardGateStatus,
    classify_thermal_risk,
    compute_safe_trust_weights,
)


class TestScaldDriftGate(unittest.TestCase):
    """Covers overflow/underflow trust weighting, scald/green-lock alerts, and quarantine."""

    def setUp(self) -> None:
        self.reducer = FlueZoneReduceService()
        self.gate = ScaldDriftGateService()
        self.rule = CuringCurveRule(
            rule_version=1,
            stage_name="yellowing_v1",
            target_dry_c=42.0,
            target_wet_c=37.0,
            target_loss_rate=1.8,
            scald_temp_limit_c=68.0,
            scald_wet_limit_c=43.0,
            green_fix_min_c=34.0,
            soft_drift_threshold=4.0,
            quarantine_threshold=12.0,
            weight_temperature=2.0,
        )

    def _rec(self, idx: int, shard: str, dry: float, wet: float, loss: float) -> ScaledRackRecord:
        return ScaledRackRecord(
            sample_id=f"r-{idx}",
            rack_id="rack-01",
            zone=("upper", "middle", "lower")[idx % 3],
            shard_id=shard,
            event_ts=1000 + idx,
            dry_bulb_c=dry,
            wet_bulb_c=wet,
            wet_bulb_depression_c=dry - wet,
            leaf_moisture_pct=65.0,
            loss_rate_pct_per_hr=loss,
            dry_z_score=0.0,
            wet_z_score=0.0,
            loss_z_score=0.0,
            mask_weight=1,
            is_late_arrival=False,
        )

    def test_extreme_positive_and_negative_affinities_never_overflow_or_nan(self) -> None:
        affinities = {"shard-a": 1e6, "shard-b": 1e6 - 1.0, "shard-c": -1e6}
        statuses = {k: ShardGateStatus.TRUSTED for k in affinities}
        weights = compute_safe_trust_weights(affinities, statuses, temperature=1.0)
        self.assertTrue(all(math.isfinite(w) and 0.0 <= w <= 1.0 for w in weights.values()))
        self.assertAlmostEqual(sum(weights.values()), 1.0, places=12)
        self.assertGreater(weights["shard-a"], weights["shard-b"])

    def test_quarantined_shards_receive_strict_zero_weight(self) -> None:
        recs = [
            self._rec(1, "shard-good", dry=42.1, wet=37.0, loss=1.8),
            self._rec(2, "shard-scald", dry=74.0, wet=48.0, loss=6.0),
        ]
        state = self.reducer.reduce_records(recs, rule_version=1)
        report = self.gate.evaluate_state(state, self.rule)
        self.assertEqual(report.quarantined_shards, ("shard-scald",))
        self.assertEqual(report.shard_weights["shard-scald"], 0.0)
        self.assertAlmostEqual(report.shard_weights["shard-good"], 1.0, places=12)

    def test_downweighted_shard_gets_damped_trust_weight(self) -> None:
        recs = [
            self._rec(1, "shard-nominal", dry=42.0, wet=37.0, loss=1.8),
            self._rec(2, "shard-mild-drift", dry=46.5, wet=38.5, loss=2.1),
        ]
        state = self.reducer.reduce_records(recs, rule_version=1)
        report = self.gate.evaluate_state(state, self.rule)
        self.assertIn("shard-mild-drift", report.downweighted_shards)
        self.assertGreater(
            report.shard_weights["shard-nominal"],
            report.shard_weights["shard-mild-drift"] * 4.0,
        )
        self.assertAlmostEqual(sum(report.shard_weights.values()), 1.0, places=12)

    def test_classifies_scald_and_green_lock_thermal_risks(self) -> None:
        scald = classify_thermal_risk(71.0, 46.0, 4.0, self.rule)
        green = classify_thermal_risk(30.0, 28.0, 0.3, self.rule)
        normal = classify_thermal_risk(42.0, 37.0, 1.8, self.rule)
        self.assertEqual(scald, DriftAlertKind.SCALD_RISK)
        self.assertEqual(green, DriftAlertKind.GREEN_LOCK_RISK)
        self.assertEqual(normal, DriftAlertKind.NONE)

    def test_all_quarantined_sets_safe_flag_and_zero_weights(self) -> None:
        recs = [
            self._rec(1, "shard-bad-1", dry=76.0, wet=50.0, loss=7.0),
            self._rec(2, "shard-bad-2", dry=78.0, wet=52.0, loss=8.0),
        ]
        state = self.reducer.reduce_records(recs, rule_version=1)
        report = self.gate.evaluate_state(state, self.rule)
        self.assertTrue(report.all_quarantined)
        self.assertEqual(sum(report.shard_weights.values()), 0.0)

    def test_rule_version_mismatch_is_rejected(self) -> None:
        recs = [self._rec(1, "shard-a", dry=42.0, wet=37.0, loss=1.8)]
        state = self.reducer.reduce_records(recs, rule_version=2)
        with self.assertRaises(RuleVersionMismatchError):
            self.gate.evaluate_state(state, self.rule)

    def test_weights_are_invariant_to_record_order(self) -> None:
        recs = [
            self._rec(1, "shard-a", dry=42.0, wet=37.0, loss=1.8),
            self._rec(2, "shard-b", dry=43.2, wet=37.5, loss=2.0),
            self._rec(3, "shard-c", dry=41.0, wet=36.5, loss=1.6),
        ]
        rep_a = self.gate.evaluate_state(self.reducer.reduce_records(recs, 1), self.rule)
        rep_b = self.gate.evaluate_state(
            self.reducer.reduce_records(list(reversed(recs)), 1), self.rule
        )
        self.assertEqual(rep_a.shard_weights, rep_b.shard_weights)


if __name__ == "__main__":
    unittest.main()
