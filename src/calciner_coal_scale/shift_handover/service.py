"""Pure adjudication logic for shift handover over multi-kiln reporting coverage.

The service is deliberately persistence-agnostic: callers supply the expected
on-duty kiln lines, per-line coverage derived from committed receipts, and the
deterministic whole-shift heat/model statistics recomputed from the same batch
of coal samples.  The adjudicator never fabricates zero/low consumption for a
silent kiln line — it withholds official certification instead.
"""

from typing import Mapping, Sequence

from calciner_coal_scale.calciner_step_update.contracts import ThermalModelState
from calciner_coal_scale.coal_heat_reducer.contracts import HeatAccumulatorState

from .contracts import (
    HANDOVER_CERTIFIED,
    HANDOVER_PARTIAL,
    HANDOVER_REJECTED,
    KilnLineCoverage,
    ShiftHandoverDecision,
    ShiftHandoverValidationError,
    normalize_kiln_lines,
)


class ShiftHandoverService:
    """Decides what a shift is allowed to hand over given kiln-line coverage."""

    def adjudicate(
        self,
        shift_id: str,
        expected_kiln_lines: Sequence[str] | Mapping[str, object],
        coverage: Sequence[KilnLineCoverage],
        heat_state: HeatAccumulatorState,
        model_state: ThermalModelState,
        state_hash: str,
        lock_rev: int,
        receipt_idempotency_keys: Sequence[str],
        require_certification: bool = False,
    ) -> ShiftHandoverDecision:
        """Bind a whole-shift recomputation to a certifiable/partial/rejected decision."""
        shift_key = str(shift_id).strip()
        if not shift_key:
            raise ShiftHandoverValidationError("shift_id must be non-empty")

        expected = normalize_kiln_lines(expected_kiln_lines)
        coverage_by_line = {item.kiln_line_id: item for item in coverage}
        unknown = sorted(set(coverage_by_line.keys()) - set(expected))
        if unknown:
            raise ShiftHandoverValidationError(
                f"Coverage references kiln lines not on duty for shift {shift_key}: {unknown}"
            )

        resolved: list[KilnLineCoverage] = []
        for line_id in expected:
            present = coverage_by_line.get(line_id)
            resolved.append(
                present
                if present is not None
                else KilnLineCoverage(
                    kiln_line_id=line_id,
                    reported=False,
                    active_sample_count=0,
                    masked_sample_count=0,
                )
            )

        effective_lines = tuple(item.kiln_line_id for item in resolved if item.effective)
        reported_any = tuple(item.kiln_line_id for item in resolved if item.reported)
        missing = tuple(item.kiln_line_id for item in resolved if not item.effective)

        total_active = sum(item.active_sample_count for item in resolved)
        total_masked = sum(item.masked_sample_count for item in resolved)

        if not effective_lines:
            status = HANDOVER_REJECTED
            reason = "no kiln line produced effective samples; nothing to hand over"
        elif missing:
            status = HANDOVER_PARTIAL
            reason = (
                f"missing effective reporting from {len(missing)} kiln line(s) {list(missing)}; "
                "official heat consumption withheld to avoid treating a silent line as low consumption"
            )
        else:
            status = HANDOVER_CERTIFIED
            reason = "all expected kiln lines reported effective samples; official result certifiable"

        if require_certification and status != HANDOVER_CERTIFIED:
            raise ShiftHandoverValidationError(
                f"shift {shift_key} cannot be certified: {reason}"
            )

        return ShiftHandoverDecision(
            shift_id=shift_key,
            rule_version=heat_state.rule_version,
            status=status,
            certifiable=status == HANDOVER_CERTIFIED,
            expected_kiln_lines=expected,
            reported_kiln_lines=reported_any,
            missing_kiln_lines=missing,
            coverage=tuple(resolved),
            total_active_count=total_active,
            total_masked_count=total_masked,
            mean_heat=heat_state.mean_heat,
            variance=heat_state.variance,
            model_weights=model_state.weights,
            model_bias=model_state.bias,
            state_hash=state_hash,
            lock_rev=lock_rev,
            receipt_idempotency_keys=tuple(sorted(receipt_idempotency_keys)),
            reason=reason,
        )
