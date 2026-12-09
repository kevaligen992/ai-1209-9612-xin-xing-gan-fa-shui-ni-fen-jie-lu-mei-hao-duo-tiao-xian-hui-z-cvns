"""End-to-end coordinator/HTTP tests for concurrent handover, dedup, and out-of-order delivery."""

import json
import threading
import unittest

from calciner_coal_scale.clinker_pad_mask import CoalScaleSpec
from calciner_coal_scale.coordinator import CalcinerCoordinator
from calciner_coal_scale.http_api import CalcinerRouter
from calciner_coal_scale.kiln_feed_stream import KilnFeedSample


class TestCoordinatorDedupHandover(unittest.TestCase):
    """Concurrency and whole-shift consistency through the top-level coordinator."""

    def setUp(self) -> None:
        self.coord = CalcinerCoordinator(db_path=":memory:")
        self.base_ts = 1_760_000_000

    def tearDown(self) -> None:
        self.coord.close()

    def _sample(self, sid, line, seq):
        return KilnFeedSample(sid, line, seq, self.base_ts + seq * 60, 14.0, 225.0,
                              22600.0, 18.0, 5.0, 880.0, 1.0, False, "cal-2026.01")

    def test_concurrent_ingests_never_double_count_samples(self) -> None:
        errors = []

        def worker(tid):
            samples = [self._sample(f"T{tid}-{i}", f"K{(tid % 3) + 1}", tid * 50 + i)
                       for i in range(4)]
            for _ in range(200):
                cur_rev = self.coord.current_lock_rev()
                try:
                    self.coord.ingest_shard(
                        f"t{tid}", f"g{tid}", samples,
                        self.base_ts + 100000, expected_lock_rev=cur_rev,
                    )
                    return
                except Exception as exc:  # optimistic lock: retry with fresh rev
                    errors.append(type(exc).__name__)
            errors.append(f"thread-{tid}-exhausted")

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # Every contended failure must be a recoverable optimistic-lock conflict.
        self.assertTrue(all(err == "OptimisticLockError" for err in errors))
        summary = self.coord.get_state_summary()
        # Exactly one committed shard per thread, hence 8 revisions and 32 unique samples.
        self.assertEqual(summary["lock_rev"], 8)
        self.assertEqual(summary["heat_summary"]["active_count"], 32)

    def test_concurrent_handover_returns_one_consistent_receipt(self) -> None:
        samples = [self._sample(f"{ln}-{i}", ln, i)
                   for ln in ("K1", "K2", "K3") for i in range(3)]
        r = self.coord.ingest_shard("base", "g", samples, self.base_ts + 100000)

        decisions = []

        def handover():
            cur_rev = self.coord.current_lock_rev()
            out = self.coord.adjudicate_handover(
                "concurrent-shift", ["K1", "K2", "K3"], expected_lock_rev=cur_rev
            )
            decisions.append(out)

        threads = [threading.Thread(target=handover) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        self.assertEqual(len(decisions), 8)
        hashes = {d["decision"]["state_hash"] for d in decisions}
        self.assertEqual(len(hashes), 1)
        self.assertEqual(hashes.pop(), r["state_hash"])
        self.assertEqual({d["decision"]["status"] for d in decisions}, {"CERTIFIED"})
        self.assertEqual(sum(1 for d in decisions if d["idempotent_replay"]), 7)

    def test_out_of_order_delivery_matches_whole_shift_accounting(self) -> None:
        # Build the canonical full-shift sample set across three kiln lines.
        full = [self._sample(f"{ln}-{i}", ln, i)
                for ln in ("K1", "K2", "K3") for i in range(6)]

        # Reference: ingest the whole shift as one ordered shard in a separate coordinator.
        ref = CalcinerCoordinator(db_path=":memory:")
        ref_res = ref.ingest_shard("whole", "all", full, self.base_ts + 100000)
        ref_handover = ref.adjudicate_handover("ref", ["K1", "K2", "K3"])

        # Subject: same samples delivered in shuffled order, split across several shards,
        # including a retransmission that duplicates a previously delivered subset.
        shuffled = list(full)
        shuffled.reverse()
        third = len(shuffled) // 3
        shard_1 = shuffled[:third]
        shard_2 = shuffled[third:2 * third]
        shard_3 = shuffled[2 * third:]
        r1 = self.coord.ingest_shard("o-1", "s1", shard_1, self.base_ts + 100000)
        r2 = self.coord.ingest_shard("o-2", "s2", shard_2, self.base_ts + 100000,
                                     expected_lock_rev=r1["lock_rev"])
        r3 = self.coord.ingest_shard("o-3", "s3", shard_3, self.base_ts + 100000,
                                     expected_lock_rev=r2["lock_rev"])
        # Retransmit a chunk of shard 1 under a new idempotency key (broken link recovery).
        dup = self.coord.ingest_shard("o-1-retry", "s1b", shard_1, self.base_ts + 100000,
                                      expected_lock_rev=r3["lock_rev"])
        self.assertEqual(dup["deduped_sample_count"], len(shard_1))
        self.assertEqual(dup["accepted_sample_count"], 0)

        handover = self.coord.adjudicate_handover(
            "ooo-shift", ["K1", "K2", "K3"], expected_lock_rev=dup["lock_rev"]
        )
        decision = handover["decision"]

        self.assertEqual(decision["status"], "CERTIFIED")
        self.assertEqual(decision["state_hash"], ref_handover["decision"]["state_hash"])
        self.assertEqual(decision["total_active_count"],
                         ref_handover["decision"]["total_active_count"])
        self.assertAlmostEqual(decision["mean_heat"],
                               ref_handover["decision"]["mean_heat"], places=12)
        self.assertEqual(decision["model_weights"],
                         ref_handover["decision"]["model_weights"])
        ref.close()


class TestHandoverHttpRoute(unittest.TestCase):
    """HTTP exposure of shift handover adjudication and validation errors."""

    def setUp(self) -> None:
        self.coord = CalcinerCoordinator(db_path=":memory:")
        self.router = CalcinerRouter(self.coord)
        self.base_ts = 1_760_000_000

    def tearDown(self) -> None:
        self.coord.close()

    def _sample(self, sid, line, seq):
        return KilnFeedSample(sid, line, seq, self.base_ts + seq * 60, 14.0, 225.0,
                              22600.0, 18.0, 5.0, 880.0, 1.0, False, "cal-2026.01")

    def test_handover_route_partial_and_certified(self) -> None:
        samples = [self._sample("K1-0", "K1", 0), self._sample("K1-1", "K1", 1)]
        ingest_body = json.dumps({
            "idempotency_key": "http-k1",
            "shard_id": "g",
            "window_cutoff_ts": self.base_ts + 100000,
            "expected_lock_rev": 0,
            "records": [s.to_dict() for s in samples],
        }).encode("utf-8")
        code, _ = self.router.dispatch("POST", "/api/v1/calciner/ingest", ingest_body)
        self.assertEqual(code, 200)

        body = json.dumps({
            "shift_id": "http-shift",
            "expected_kiln_lines": ["K1", "K2"],
            "expected_lock_rev": 1,
        }).encode("utf-8")
        code, res = self.router.dispatch("POST", "/api/v1/calciner/shift-handover", body)
        self.assertEqual(code, 200)
        self.assertEqual(res["decision"]["status"], "PARTIAL")
        self.assertEqual(res["decision"]["missing_kiln_lines"], ["K2"])

        # Require certification on the incomplete shift -> 400.
        bad = json.dumps({
            "shift_id": "http-shift-strict",
            "expected_kiln_lines": ["K1", "K2"],
            "require_certification": True,
        }).encode("utf-8")
        code, err = self.router.dispatch("POST", "/api/v1/calciner/shift-handover", bad)
        self.assertEqual(code, 400)
        self.assertEqual(err["error"], "bad_request")

    def test_handover_route_registered(self) -> None:
        _, routes = self.router.dispatch("GET", "/routes")
        self.assertIn("POST /api/v1/calciner/shift-handover", routes["routes"])


if __name__ == "__main__":
    unittest.main()
