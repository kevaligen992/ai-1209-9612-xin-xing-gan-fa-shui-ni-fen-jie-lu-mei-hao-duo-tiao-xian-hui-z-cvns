"""Contracts for SQLite WAL kiln checkpointing, optimistic locking, and rollback."""

from dataclasses import dataclass

from calciner_coal_scale.calciner_step_update.contracts import ThermalModelState
from calciner_coal_scale.clinker_pad_mask.contracts import CoalScaleSpec
from calciner_coal_scale.coal_heat_reducer.contracts import HeatAccumulatorState
from calciner_coal_scale.shift_handover.contracts import ShiftHandoverDecision


class OptimisticLockError(RuntimeError):
    """Raised when expected_lock_rev does not match current SQLite WAL ledger revision."""


class LedgerNotFoundError(KeyError):
    """Raised when a requested rule version or shard idempotency key is absent."""


@dataclass(frozen=True)
class CheckpointSnapshot:
    """Persisted checkpoint snapshot combining thermal statistics and model weights."""

    ckpt_id: int
    rule_version: str
    lock_rev: int
    step_index: int
    model_state: ThermalModelState
    heat_state: HeatAccumulatorState
    state_hash: str
    status: str
    journal_mode: str


@dataclass(frozen=True)
class CommitReceipt:
    """Receipt returned after committing or replaying a shard batch.

    ``deduped_sample_count`` counts coal samples that were already accounted for
    under another committed shard (broken-line retransmission or a re-packaged
    retry) and were therefore excluded from the ledger rather than double counted.
    ``accepted_sample_count`` is the number of samples this commit actually added.
    """

    idempotency_key: str
    shard_id: str
    rule_version: str
    lock_rev: int
    idempotent_replay: bool
    checkpoint: CheckpointSnapshot
    accepted_sample_count: int = 0
    deduped_sample_count: int = 0
    duplicate_within_shard_count: int = 0


@dataclass(frozen=True)
class RetractionReceipt:
    """Receipt returned after retracting a committed late shard and recomputing state."""

    retracted_key: str
    reason: str
    prev_lock_rev: int
    new_lock_rev: int
    remaining_shard_count: int
    checkpoint: CheckpointSnapshot


@dataclass(frozen=True)
class RollbackOutcome:
    """Outcome of rolling back calibration rules and isolating stale checkpoints/shards."""

    target_rule: CoalScaleSpec
    prev_rule_version: str
    prev_lock_rev: int
    new_lock_rev: int
    isolated_shard_count: int
    isolated_ckpt_count: int
    checkpoint: CheckpointSnapshot


@dataclass(frozen=True)
class ShiftHandoverReceipt:
    """Persisted receipt of an adjudicated shift handover bound to one state hash."""

    shift_id: str
    lock_rev: int
    decision: ShiftHandoverDecision
    idempotent_replay: bool = False
