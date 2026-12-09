"""Tests for sample-level idempotent dedup, re-packaged retries, and shift handover ledger."""

from pathlib import Path
import tempfile
import unittest

from calciner_coal_scale.cement_wal_ckpt import (
    CementWalCheckpointService,
    OptimisticLockError,
)
from calciner_coal_scale.clinker_pad_mask import ClinkerPadMaskService, CoalScaleSpec
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample
from calciner_coal_scale.shift_handover import (
    HANDOVER_CERTIFIED,
    HANDOVER_PARTIAL,
)


class TestSampleDedupAndHandover(unittest.TestCase):
    """Coal samples must be counted once across retransmission, re-split shards, and handovers."""

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "dedup_wal.sqlite3"
        self.spec = CoalScaleSpec(rule_version="cal-2026.01")
        self.masker = ClinkerPadMaskService(self.spec)
        self.wal = CementWalCheckpointService(self.db_path, initial_rule=self.spec)
        self.base_ts = 1_760_000_000

    def tearDown(self) -> None:
        self.wal.close()
        self.tmpdir.cleanup()

    def _records(self, prefix, line, count, seq_start=0):
        samples = [
            KilnFeedSample(
                f"{prefix}-{i}", line, seq_start + i, self.base_ts + i * 60,
                14.0 + 0.1 * i, 225.0, 22600.0, 18.0, 5.0, 880.0, 1.0,
                False, self.spec.rule_version,
            )
            for i in range(count)
        ]
        return self.masker.process_batch(samples).records

    def test_retransmitted_samples_under_new_key_are_deduped(self) -> None:
        recs = self._records("COAL", "K1", 4)
        first = self.wal.commit_shard_batch("key-1", "shard-a", recs, expected_lock_rev=0)
        self.assertEqual(first.accepted_sample_count, 4)
        self.assertEqual(first.checkpoint.heat_state.active_count, 4)

        # Broken-line retransmission: identical coal samples, brand new idempotency key.
        retry = self.wal.commit_shard_batch("key-1-retry", "shard-b", recs,
                                            expected_lock_rev=first.lock_rev)
        self.assertEqual(retry.accepted_sample_count, 0)
        self.assertEqual(retry.deduped_sample_count, 4)
        self.assertEqual(retry.checkpoint.heat_state.active_count, 4)
        self.assertEqual(retry.checkpoint.state_hash, first.checkpoint.state_hash)

    def test_repackaged_retry_with_partial_overlap_counts_only_new_samples(self) -> None:
        recs_a = self._records("A", "K1", 4)
        r_a = self.wal.commit_shard_batch("pack-1", "g1", recs_a, expected_lock_rev=0)

        # New shard split reuses two old canonical samples and introduces two new ones.
        overlap = recs_a[:2] + self._records("B", "K2", 2)
        r_b = self.wal.commit_shard_batch("pack-2", "g2", overlap,
                                          expected_lock_rev=r_a.lock_rev)
        self.assertEqual(r_b.accepted_sample_count, 2)
        self.assertEqual(r_b.deduped_sample_count, 2)
        self.assertEqual(r_b.checkpoint.heat_state.active_count, 6)

        # Whole-shift recomputation equals a single canonical ingestion of the union.
        union = recs_a + self._records("B", "K2", 2)
        direct = self.wal._reducer.reduce_records(union, rule_version=self.spec.rule_version)
        self.assertAlmostEqual(
            r_b.checkpoint.heat_state.mean_heat, direct.mean_heat, places=12
        )

    def test_duplicate_samples_within_one_shard_are_counted_once(self) -> None:
        recs = self._records("DUP", "K1", 3)
        duplicated = tuple(recs) + tuple(recs[:2])
        receipt = self.wal.commit_shard_batch("dup-shard", "g", duplicated, expected_lock_rev=0)
        self.assertEqual(receipt.accepted_sample_count, 3)
        self.assertEqual(receipt.duplicate_within_shard_count, 2)
        self.assertEqual(receipt.checkpoint.heat_state.active_count, 3)

    def test_replay_returns_checkpoint_bound_to_original_commit(self) -> None:
        recs_a = self._records("A", "K1", 2)
        r_a = self.wal.commit_shard_batch("idem-x", "g1", recs_a, expected_lock_rev=0)
        recs_b = self._records("B", "K2", 2)
        r_b = self.wal.commit_shard_batch("idem-y", "g2", recs_b, expected_lock_rev=r_a.lock_rev)

        replay = self.wal.commit_shard_batch("idem-x", "g1", recs_a,
                                             expected_lock_rev=r_b.lock_rev)
        self.assertTrue(replay.idempotent_replay)
        # The old receipt still describes the original batch's state hash, not the latest.
        self.assertEqual(replay.lock_rev, r_a.lock_rev)
        self.assertEqual(replay.checkpoint.state_hash, r_a.checkpoint.state_hash)
        self.assertNotEqual(replay.checkpoint.state_hash, r_b.checkpoint.state_hash)

    def test_retraction_releases_sample_slots_for_corrected_retransmission(self) -> None:
        recs = self._records("RX", "K1", 3)
        r1 = self.wal.commit_shard_batch("rx-1", "g", recs, expected_lock_rev=0)
        retract = self.wal.retract_shard("rx-1", "correction", expected_lock_rev=r1.lock_rev)
        self.assertEqual(retract.checkpoint.heat_state.active_count, 0)

        r2 = self.wal.commit_shard_batch("rx-2", "g2", recs,
                                         expected_lock_rev=retract.new_lock_rev)
        self.assertEqual(r2.accepted_sample_count, 3)
        self.assertEqual(r2.deduped_sample_count, 0)
        self.assertEqual(r2.checkpoint.heat_state.active_count, 3)

    def test_handover_partial_then_certified_and_replay_stability(self) -> None:
        recs_k1 = self._records("K1", "K1", 3)
        r1 = self.wal.commit_shard_batch("h-k1", "g1", recs_k1, expected_lock_rev=0)

        partial = self.wal.adjudicate_shift_handover(
            "shift-night", ["K1", "K2"], expected_lock_rev=r1.lock_rev
        )
        self.assertFalse(partial.idempotent_replay)
        self.assertEqual(partial.decision.status, HANDOVER_PARTIAL)
        self.assertEqual(partial.decision.missing_kiln_lines, ("K2",))
        self.assertFalse(partial.decision.certifiable)
        self.assertEqual(partial.decision.state_hash, r1.checkpoint.state_hash)

        recs_k2 = self._records("K2", "K2", 2)
        r2 = self.wal.commit_shard_batch("h-k2", "g2", recs_k2,
                                         expected_lock_rev=partial.lock_rev)

        # Replaying the same shift must return the original PARTIAL adjudication,
        # never silently adopt the newer checkpoint.
        replay = self.wal.adjudicate_shift_handover(
            "shift-night", ["K1", "K2"], expected_lock_rev=r2.lock_rev
        )
        self.assertTrue(replay.idempotent_replay)
        self.assertEqual(replay.decision.status, HANDOVER_PARTIAL)
        self.assertEqual(replay.decision.state_hash, r1.checkpoint.state_hash)

        # A fresh shift over the now-complete lines is certifiable.
        certified = self.wal.adjudicate_shift_handover(
            "shift-morning", ["K1", "K2"], expected_lock_rev=r2.lock_rev
        )
        self.assertEqual(certified.decision.status, HANDOVER_CERTIFIED)
        self.assertTrue(certified.decision.certifiable)
        self.assertEqual(certified.decision.total_active_count, 5)
        self.assertEqual(certified.decision.state_hash, r2.checkpoint.state_hash)

    def test_handover_optimistic_lock_conflict(self) -> None:
        recs = self._records("L", "K1", 2)
        r1 = self.wal.commit_shard_batch("lk-1", "g", recs, expected_lock_rev=0)
        with self.assertRaises(OptimisticLockError):
            self.wal.adjudicate_shift_handover(
                "stale-shift", ["K1"], expected_lock_rev=r1.lock_rev - 1
            )

    def test_handover_ignores_samples_from_lines_not_on_duty(self) -> None:
        recs = self._records("K3", "K3", 2)
        r1 = self.wal.commit_shard_batch("offduty", "g", recs, expected_lock_rev=0)
        decision = self.wal.adjudicate_shift_handover(
            "roster-only-k1", ["K1"], expected_lock_rev=r1.lock_rev
        )
        # K3 samples exist in the ledger but K1 never reported -> rejected, not low consumption.
        self.assertEqual(decision.decision.status, "REJECTED")
        self.assertEqual(decision.decision.total_active_count, 0)
        self.assertEqual(decision.decision.coverage[0].kiln_line_id, "K1")


if __name__ == "__main__":
    unittest.main()
