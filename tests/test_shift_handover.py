"""Unit tests for shift handover adjudication over multi-kiln reporting coverage."""

import unittest

from calciner_coal_scale.calciner_step_update import CalcinerStepUpdateService
from calciner_coal_scale.clinker_pad_mask import CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer import CoalHeatReducerService
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService
from calciner_coal_scale.shift_handover import (
    HANDOVER_CERTIFIED,
    HANDOVER_PARTIAL,
    HANDOVER_REJECTED,
    KilnLineCoverage,
    ShiftHandoverService,
    ShiftHandoverValidationError,
)


class TestShiftHandover(unittest.TestCase):
    """Tests certifiable/partial/rejected adjudication without treating silent lines as low use."""

    def setUp(self) -> None:
        self.svc = ShiftHandoverService()
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")
        self.reducer = CoalHeatReducerService()
        self.stepper = CalcinerStepUpdateService()
        self.masker = ClinkerPadMaskService(self.spec)
        self.base_ts = 1_760_000_000

    def _states(self, samples):
        records = self.masker.process_batch(samples).records
        heat = self.reducer.reduce_records(records, rule_version=self.spec.rule_version)
        model = self.stepper.initial_model(self.spec.rule_version)
        if records:
            grad = self.stepper.accumulate_gradients(records, model)
            model = self.stepper.apply_step(model, grad).model_state
        return heat, model

    def _sample(self, sid, line, seq):
        return KilnFeedSample(sid, line, seq, self.base_ts + seq * 60, 14.0, 225.0,
                              22600.0, 18.0, 5.0, 880.0, 1.0, False, self.spec.rule_version)

    def test_all_lines_reporting_is_certified(self) -> None:
        samples = [self._sample(f"{ln}-{i}", ln, i) for ln in ("K1", "K2") for i in range(3)]
        heat, model = self._states(samples)
        coverage = (
            KilnLineCoverage("K1", True, 3, 0),
            KilnLineCoverage("K2", True, 3, 0),
        )
        decision = self.svc.adjudicate(
            "s1", ["K1", "K2"], coverage, heat, model, "hash-1", 7, ("k-a", "k-b")
        )
        self.assertEqual(decision.status, HANDOVER_CERTIFIED)
        self.assertTrue(decision.certifiable)
        self.assertEqual(decision.missing_kiln_lines, ())
        self.assertEqual(decision.total_active_count, 6)

    def test_missing_line_is_partial_and_withholds_certification(self) -> None:
        samples = [self._sample(f"K1-{i}", "K1", i) for i in range(3)]
        heat, model = self._states(samples)
        coverage = (KilnLineCoverage("K1", True, 3, 0),)
        decision = self.svc.adjudicate(
            "s2", ["K1", "K2", "K3"], coverage, heat, model, "hash-2", 5, ("k-a",)
        )
        self.assertEqual(decision.status, HANDOVER_PARTIAL)
        self.assertFalse(decision.certifiable)
        self.assertEqual(decision.missing_kiln_lines, ("K2", "K3"))
        # A silent line must contribute nothing rather than be counted as zero/low consumption.
        self.assertEqual(decision.total_active_count, 3)
        self.assertIn("withheld", decision.reason)

    def test_line_with_only_masked_samples_is_not_effective(self) -> None:
        coverage = (
            KilnLineCoverage("K1", True, 4, 0),
            KilnLineCoverage("K2", True, 0, 2),
        )
        heat, model = self._states([self._sample("K1-0", "K1", 0)])
        decision = self.svc.adjudicate(
            "s3", ["K1", "K2"], coverage, heat, model, "hash-3", 3, ("k-a",)
        )
        self.assertEqual(decision.status, HANDOVER_PARTIAL)
        self.assertEqual(decision.missing_kiln_lines, ("K2",))

    def test_no_effective_line_is_rejected(self) -> None:
        heat = self.reducer.empty_state(self.spec.rule_version)
        model = self.stepper.initial_model(self.spec.rule_version)
        decision = self.svc.adjudicate(
            "s4", ["K1"], (), heat, model, "hash-4", 0, ()
        )
        self.assertEqual(decision.status, HANDOVER_REJECTED)
        self.assertFalse(decision.certifiable)

    def test_require_certification_raises_on_partial(self) -> None:
        heat = self.reducer.empty_state(self.spec.rule_version)
        model = self.stepper.initial_model(self.spec.rule_version)
        with self.assertRaises(ShiftHandoverValidationError):
            self.svc.adjudicate(
                "s5", ["K1", "K2"], (), heat, model, "hash-5", 0, (),
                require_certification=True,
            )

    def test_unknown_coverage_line_and_blank_shift_are_rejected(self) -> None:
        heat, model = self._states([self._sample("K1-0", "K1", 0)])
        coverage = (
            KilnLineCoverage("K1", True, 1, 0),
            KilnLineCoverage("K9", True, 1, 0),
        )
        with self.assertRaises(ShiftHandoverValidationError):
            self.svc.adjudicate("s6", ["K1"], coverage, heat, model, "h", 1, ())
        with self.assertRaises(ShiftHandoverValidationError):
            self.svc.adjudicate("   ", ["K1"], coverage, heat, model, "h", 1, ())

    def test_decision_roundtrips_through_dict(self) -> None:
        heat, model = self._states([self._sample("K1-0", "K1", 0)])
        decision = self.svc.adjudicate(
            "s7", ["K1"], (KilnLineCoverage("K1", True, 1, 0),),
            heat, model, "hash-7", 2, ("k-a",),
        )
        payload = decision.to_dict()
        self.assertEqual(payload["shift_id"], "s7")
        self.assertEqual(payload["status"], HANDOVER_CERTIFIED)
        self.assertEqual(payload["model_weights"], list(model.weights))
        self.assertEqual(payload["coverage"][0]["kiln_line_id"], "K1")


if __name__ == "__main__":
    unittest.main()
