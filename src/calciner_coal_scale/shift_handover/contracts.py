"""Contracts for shift handover adjudication across multi-kiln coal/heat reporting.

A shift is only *certifiable* (eligible to publish official clinker heat consumption)
when every kiln line expected on duty has reported at least one effective sample.
A missing kiln line must never be silently treated as low/zero consumption: the
adjudicator either returns a PARTIAL provisional result that explicitly withholds
official certification, or rejects the handover outright when certification is
required.
"""

from dataclasses import dataclass
from typing import Mapping

# Handover decision statuses.
HANDOVER_CERTIFIED = "CERTIFIED"
HANDOVER_PARTIAL = "PARTIAL"
HANDOVER_REJECTED = "REJECTED"

CERTIFIABLE_STATUSES = frozenset({HANDOVER_CERTIFIED})


class ShiftHandoverValidationError(ValueError):
    """Raised when a handover request violates structural invariants."""


@dataclass(frozen=True)
class KilnLineCoverage:
    """Per-kiln-line reporting coverage for one shift window."""

    kiln_line_id: str
    reported: bool
    active_sample_count: int
    masked_sample_count: int

    @property
    def effective(self) -> bool:
        """A line counts as effectively reported only when it has active samples."""
        return self.reported and self.active_sample_count > 0


@dataclass(frozen=True)
class ShiftHandoverDecision:
    """Adjudication outcome binding a receipt batch to one deterministic shift result."""

    shift_id: str
    rule_version: str
    status: str
    expected_kiln_lines: tuple[str, ...]
    reported_kiln_lines: tuple[str, ...]
    missing_kiln_lines: tuple[str, ...]
    certifiable: bool
    coverage: tuple[KilnLineCoverage, ...]
    total_active_count: int
    total_masked_count: int
    mean_heat: float
    variance: float
    model_weights: tuple[float, float, float, float]
    model_bias: float
    state_hash: str
    lock_rev: int
    receipt_idempotency_keys: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, object]:
        """Serialize the adjudication decision into a JSON-friendly dictionary."""
        return {
            "shift_id": self.shift_id,
            "rule_version": self.rule_version,
            "status": self.status,
            "certifiable": self.certifiable,
            "expected_kiln_lines": list(self.expected_kiln_lines),
            "reported_kiln_lines": list(self.reported_kiln_lines),
            "missing_kiln_lines": list(self.missing_kiln_lines),
            "coverage": [
                {
                    "kiln_line_id": item.kiln_line_id,
                    "reported": item.reported,
                    "effective": item.effective,
                    "active_sample_count": item.active_sample_count,
                    "masked_sample_count": item.masked_sample_count,
                }
                for item in self.coverage
            ],
            "total_active_count": self.total_active_count,
            "total_masked_count": self.total_masked_count,
            "mean_heat": self.mean_heat,
            "variance": self.variance,
            "model_weights": list(self.model_weights),
            "model_bias": self.model_bias,
            "state_hash": self.state_hash,
            "lock_rev": self.lock_rev,
            "receipt_idempotency_keys": list(self.receipt_idempotency_keys),
            "reason": self.reason,
        }


def normalize_kiln_lines(expected: Mapping[str, object] | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Normalize the expected-on-duty kiln line list into a sorted unique tuple."""
    if isinstance(expected, Mapping):
        raw = list(expected.keys())
    else:
        raw = list(expected)
    cleaned = sorted({str(item).strip() for item in raw if str(item).strip()})
    if not cleaned:
        raise ShiftHandoverValidationError("expected_kiln_lines must be non-empty")
    return tuple(cleaned)
