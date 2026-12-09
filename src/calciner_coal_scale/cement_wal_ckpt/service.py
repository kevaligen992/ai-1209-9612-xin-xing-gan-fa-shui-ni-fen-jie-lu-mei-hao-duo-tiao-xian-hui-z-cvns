"""SQLite WAL checkpoint ledger with BEGIN IMMEDIATE locks, idempotency, retraction, and rollback."""

import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Sequence

from calciner_coal_scale.ash_scale_fence.contracts import StaleRuleFenceError
from calciner_coal_scale.calciner_step_update.contracts import (
    RegressionStepConfig,
    ThermalModelState,
)
from calciner_coal_scale.calciner_step_update.service import CalcinerStepUpdateService
from calciner_coal_scale.clinker_pad_mask.contracts import (
    CoalScaleSpec,
    ScaledClinkerRecord,
)
from calciner_coal_scale.coal_heat_reducer.contracts import HeatAccumulatorState
from calciner_coal_scale.coal_heat_reducer.service import CoalHeatReducerService
from calciner_coal_scale.shift_handover.contracts import (
    KilnLineCoverage,
    ShiftHandoverDecision,
)
from calciner_coal_scale.shift_handover.service import ShiftHandoverService

from .contracts import (
    CheckpointSnapshot,
    CommitReceipt,
    LedgerNotFoundError,
    OptimisticLockError,
    RetractionReceipt,
    RollbackOutcome,
    ShiftHandoverReceipt,
)


def _encode_records(records: Sequence[ScaledClinkerRecord]) -> str:
    payload = [
        {
            "sample_id": r.sample_id,
            "kiln_line_id": r.kiln_line_id,
            "batch_seq": r.batch_seq,
            "sample_ts": r.sample_ts,
            "rule_version": r.rule_version,
            "effective_weight": r.effective_weight,
            "masked": r.masked,
            "mask_reason": r.mask_reason,
            "heat_rate_kcal_per_kg": r.heat_rate_kcal_per_kg,
            "mantissa": r.mantissa,
            "exp2": r.exp2,
            "features": list(r.features),
            "target_residual": r.target_residual,
        }
        for r in records
    ]
    return json.dumps(payload, separators=(",", ":"), sort_keys=True)


def _decode_records(raw_json: str) -> list[ScaledClinkerRecord]:
    rows = json.loads(raw_json)
    return [
        ScaledClinkerRecord(
            sample_id=str(item["sample_id"]),
            kiln_line_id=str(item["kiln_line_id"]),
            batch_seq=int(item["batch_seq"]),
            sample_ts=int(item["sample_ts"]),
            rule_version=str(item["rule_version"]),
            effective_weight=float(item["effective_weight"]),
            masked=bool(item["masked"]),
            mask_reason=str(item["mask_reason"]),
            heat_rate_kcal_per_kg=float(item["heat_rate_kcal_per_kg"]),
            mantissa=float(item["mantissa"]),
            exp2=int(item["exp2"]),
            features=tuple(float(v) for v in item["features"]),  # type: ignore[arg-type]
            target_residual=float(item["target_residual"]),
        )
        for item in rows
    ]


def _encode_heat_state(state: HeatAccumulatorState) -> str:
    return json.dumps(
        {
            "rule_version": state.rule_version,
            "active_count": state.active_count,
            "masked_count": state.masked_count,
            "total_weight_dec": state.total_weight_dec,
            "mean_heat_dec": state.mean_heat_dec,
            "sum_sq_dev_dec": state.sum_sq_dev_dec,
            "weighted_feature_sums_dec": list(state.weighted_feature_sums_dec),
            "weighted_residual_sum_dec": state.weighted_residual_sum_dec,
            "per_kiln_counts": [list(pair) for pair in state.per_kiln_counts],
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def _decode_heat_state(raw_json: str) -> HeatAccumulatorState:
    data = json.loads(raw_json)
    return HeatAccumulatorState(
        rule_version=str(data["rule_version"]),
        active_count=int(data["active_count"]),
        masked_count=int(data["masked_count"]),
        total_weight_dec=str(data["total_weight_dec"]),
        mean_heat_dec=str(data["mean_heat_dec"]),
        sum_sq_dev_dec=str(data["sum_sq_dev_dec"]),
        weighted_feature_sums_dec=tuple(str(v) for v in data["weighted_feature_sums_dec"]),  # type: ignore[arg-type]
        weighted_residual_sum_dec=str(data["weighted_residual_sum_dec"]),
        per_kiln_counts=tuple((str(k), int(v)) for k, v in data["per_kiln_counts"]),
    )


def _encode_model_state(state: ThermalModelState) -> str:
    return json.dumps(state.to_dict(), separators=(",", ":"), sort_keys=True)


def _decode_model_state(raw_json: str) -> ThermalModelState:
    data = json.loads(raw_json)
    return ThermalModelState(
        rule_version=str(data["rule_version"]),
        step_index=int(data["step_index"]),
        weights=tuple(float(v) for v in data["weights"]),  # type: ignore[arg-type]
        bias=float(data["bias"]),
        last_loss=float(data["last_loss"]),
        last_grad_norm=float(data["last_grad_norm"]),
    )


def _compute_state_hash(rule_version: str, model_json: str, heat_json: str) -> str:
    digest = hashlib.sha256(f"{rule_version}|{model_json}|{heat_json}".encode("utf-8"))
    return digest.hexdigest()[:16]


def _encode_handover_decision(decision: ShiftHandoverDecision) -> str:
    return json.dumps(decision.to_dict(), separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def _decode_handover_decision(raw_json: str) -> ShiftHandoverDecision:
    data = json.loads(raw_json)
    return ShiftHandoverDecision(
        shift_id=str(data["shift_id"]),
        rule_version=str(data["rule_version"]),
        status=str(data["status"]),
        expected_kiln_lines=tuple(str(v) for v in data["expected_kiln_lines"]),
        reported_kiln_lines=tuple(str(v) for v in data["reported_kiln_lines"]),
        missing_kiln_lines=tuple(str(v) for v in data["missing_kiln_lines"]),
        certifiable=bool(data["certifiable"]),
        coverage=tuple(
            KilnLineCoverage(
                kiln_line_id=str(item["kiln_line_id"]),
                reported=bool(item["reported"]),
                active_sample_count=int(item["active_sample_count"]),
                masked_sample_count=int(item["masked_sample_count"]),
            )
            for item in data["coverage"]
        ),
        total_active_count=int(data["total_active_count"]),
        total_masked_count=int(data["total_masked_count"]),
        mean_heat=float(data["mean_heat"]),
        variance=float(data["variance"]),
        model_weights=tuple(float(v) for v in data["model_weights"]),
        model_bias=float(data["model_bias"]),
        state_hash=str(data["state_hash"]),
        lock_rev=int(data["lock_rev"]),
        receipt_idempotency_keys=tuple(str(v) for v in data["receipt_idempotency_keys"]),
        reason=str(data["reason"]),
    )


class CementWalCheckpointService:
    """Persists calibration rules, shard ledgers, and thermal model checkpoints in SQLite WAL."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        initial_rule: CoalScaleSpec | None = None,
        step_config: RegressionStepConfig | None = None,
    ) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        self._reducer = CoalHeatReducerService()
        self._stepper = CalcinerStepUpdateService(step_config)
        self._handover = ShiftHandoverService()
        self._journal_mode = self._init_schema(initial_rule or CoalScaleSpec(rule_version="cal-2026.01"))

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    def _init_schema(self, default_rule: CoalScaleSpec) -> str:
        cur = self._conn.cursor()
        mode_row = cur.execute("PRAGMA journal_mode=WAL;").fetchone()
        journal_mode = str(mode_row[0]).upper() if mode_row else "UNKNOWN"
        self._journal_mode = journal_mode
        cur.execute("PRAGMA synchronous=NORMAL;")
        cur.execute("PRAGMA busy_timeout=5000;")

        ddl_statements = (
            """
            CREATE TABLE IF NOT EXISTS calibration_rules (
                rule_version TEXT PRIMARY KEY,
                base_qnet_kj_per_kg REAL NOT NULL,
                ash_penalty_coeff REAL NOT NULL,
                moisture_penalty_coeff REAL NOT NULL,
                scale_multiplier REAL NOT NULL,
                clinker_target_kcal_per_kg REAL NOT NULL,
                rule_order INTEGER NOT NULL,
                is_active INTEGER NOT NULL,
                created_ts INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS ledger_meta (
                meta_key TEXT PRIMARY KEY,
                lock_rev INTEGER NOT NULL,
                active_rule_version TEXT NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS batch_ingest_ledger (
                idempotency_key TEXT PRIMARY KEY,
                shard_id TEXT NOT NULL,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                record_count INTEGER NOT NULL,
                heat_state_json TEXT NOT NULL,
                records_json TEXT NOT NULL,
                status TEXT NOT NULL,
                created_ts INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS kiln_checkpoints (
                ckpt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                step_index INTEGER NOT NULL,
                model_state_json TEXT NOT NULL,
                heat_state_json TEXT NOT NULL,
                state_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                updated_ts INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS retraction_audit (
                retract_id INTEGER PRIMARY KEY AUTOINCREMENT,
                idempotency_key TEXT NOT NULL,
                reason TEXT NOT NULL,
                prev_lock_rev INTEGER NOT NULL,
                new_lock_rev INTEGER NOT NULL,
                created_ts INTEGER NOT NULL
            )
            """,
            """
            CREATE TABLE IF NOT EXISTS sample_dedup_ledger (
                rule_version TEXT NOT NULL,
                kiln_line_id TEXT NOT NULL,
                batch_seq INTEGER NOT NULL,
                sample_ts INTEGER NOT NULL,
                sample_id TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                shard_id TEXT NOT NULL,
                status TEXT NOT NULL,
                created_ts INTEGER NOT NULL,
                PRIMARY KEY (rule_version, kiln_line_id, batch_seq, sample_ts, sample_id)
            )
            """,
            """
            CREATE INDEX IF NOT EXISTS idx_sample_dedup_key
            ON sample_dedup_ledger (idempotency_key, status)
            """,
            """
            CREATE TABLE IF NOT EXISTS shift_handover_ledger (
                shift_id TEXT PRIMARY KEY,
                rule_version TEXT NOT NULL,
                lock_rev INTEGER NOT NULL,
                state_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                expected_kiln_lines TEXT NOT NULL,
                decision_json TEXT NOT NULL,
                created_ts INTEGER NOT NULL
            )
            """,
        )
        cur.execute("BEGIN IMMEDIATE;")
        try:
            for stmt in ddl_statements:
                cur.execute(stmt)
            meta = cur.execute("SELECT lock_rev, active_rule_version FROM ledger_meta WHERE meta_key='primary'").fetchone()
            now_ts = int(time.time())
            if meta is None:
                cur.execute(
                    """
                    INSERT INTO calibration_rules (
                        rule_version, base_qnet_kj_per_kg, ash_penalty_coeff,
                        moisture_penalty_coeff, scale_multiplier, clinker_target_kcal_per_kg,
                        rule_order, is_active, created_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, 1, ?)
                    """,
                    (
                        default_rule.rule_version,
                        default_rule.base_qnet_kj_per_kg,
                        default_rule.ash_penalty_coeff,
                        default_rule.moisture_penalty_coeff,
                        default_rule.scale_multiplier,
                        default_rule.clinker_target_kcal_per_kg,
                        now_ts,
                    ),
                )
                cur.execute(
                    "INSERT INTO ledger_meta (meta_key, lock_rev, active_rule_version) VALUES ('primary', 0, ?)",
                    (default_rule.rule_version,),
                )
                model_init = self._stepper.initial_model(default_rule.rule_version)
                heat_init = self._reducer.empty_state(default_rule.rule_version)
                self._insert_checkpoint(cur, default_rule.rule_version, 0, model_init, heat_init, now_ts)
            cur.execute("COMMIT;")
        except Exception:
            if self._conn.in_transaction:
                cur.execute("ROLLBACK;")
            raise
        return journal_mode

    def _insert_checkpoint(
        self,
        cur: sqlite3.Cursor,
        rule_version: str,
        lock_rev: int,
        model_state: ThermalModelState,
        heat_state: HeatAccumulatorState,
        now_ts: int,
    ) -> CheckpointSnapshot:
        cur.execute(
            "UPDATE kiln_checkpoints SET status='SUPERSEDED' WHERE rule_version=? AND status='ACTIVE'",
            (rule_version,),
        )
        m_json = _encode_model_state(model_state)
        h_json = _encode_heat_state(heat_state)
        state_hash = _compute_state_hash(rule_version, m_json, h_json)
        cur.execute(
            """
            INSERT INTO kiln_checkpoints (
                rule_version, lock_rev, step_index, model_state_json,
                heat_state_json, state_hash, status, updated_ts
            ) VALUES (?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
            """,
            (rule_version, lock_rev, model_state.step_index, m_json, h_json, state_hash, now_ts),
        )
        ckpt_id = int(cur.lastrowid or 0)
        return CheckpointSnapshot(
            ckpt_id=ckpt_id,
            rule_version=rule_version,
            lock_rev=lock_rev,
            step_index=model_state.step_index,
            model_state=model_state,
            heat_state=heat_state,
            state_hash=state_hash,
            status="ACTIVE",
            journal_mode=self._journal_mode,
        )

    def _read_meta(self, cur: sqlite3.Cursor) -> tuple[int, str]:
        row = cur.execute("SELECT lock_rev, active_rule_version FROM ledger_meta WHERE meta_key='primary'").fetchone()
        if row is None:
            raise LedgerNotFoundError("Primary ledger metadata missing")
        return int(row["lock_rev"]), str(row["active_rule_version"])

    def _read_active_checkpoint(self, cur: sqlite3.Cursor, rule_version: str) -> CheckpointSnapshot:
        row = cur.execute(
            """
            SELECT * FROM kiln_checkpoints
            WHERE rule_version=? AND status='ACTIVE'
            ORDER BY ckpt_id DESC LIMIT 1
            """,
            (rule_version,),
        ).fetchone()
        if row is None:
            raise LedgerNotFoundError(f"No ACTIVE checkpoint for rule {rule_version}")
        return CheckpointSnapshot(
            ckpt_id=int(row["ckpt_id"]),
            rule_version=str(row["rule_version"]),
            lock_rev=int(row["lock_rev"]),
            step_index=int(row["step_index"]),
            model_state=_decode_model_state(str(row["model_state_json"])),
            heat_state=_decode_heat_state(str(row["heat_state_json"])),
            state_hash=str(row["state_hash"]),
            status=str(row["status"]),
            journal_mode=self._journal_mode,
        )

    def current_status(self) -> tuple[int, CoalScaleSpec, CheckpointSnapshot]:
        """Return current lock_rev, active CoalScaleSpec, and latest ACTIVE checkpoint."""
        cur = self._conn.cursor()
        lock_rev, active_rule = self._read_meta(cur)
        rule_row = cur.execute(
            "SELECT * FROM calibration_rules WHERE rule_version=?",
            (active_rule,),
        ).fetchone()
        if rule_row is None:
            raise LedgerNotFoundError(f"Active rule {active_rule} missing")
        spec = CoalScaleSpec(
            rule_version=str(rule_row["rule_version"]),
            base_qnet_kj_per_kg=float(rule_row["base_qnet_kj_per_kg"]),
            ash_penalty_coeff=float(rule_row["ash_penalty_coeff"]),
            moisture_penalty_coeff=float(rule_row["moisture_penalty_coeff"]),
            scale_multiplier=float(rule_row["scale_multiplier"]),
            clinker_target_kcal_per_kg=float(rule_row["clinker_target_kcal_per_kg"]),
        )
        ckpt = self._read_active_checkpoint(cur, active_rule)
        return lock_rev, spec, ckpt

    def register_rule_version(
        self,
        spec: CoalScaleSpec,
        activate: bool = True,
        expected_lock_rev: int | None = None,
    ) -> int:
        """Register a calibration rule revision and optionally switch active version."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, active_rule = self._read_meta(cur)
            if expected_lock_rev is not None and expected_lock_rev != lock_rev:
                raise OptimisticLockError(f"Expected lock_rev {expected_lock_rev}, actual {lock_rev}")

            now_ts = int(time.time())
            max_order_row = cur.execute("SELECT COALESCE(MAX(rule_order), 0) FROM calibration_rules").fetchone()
            next_order = int(max_order_row[0]) + 1
            existing = cur.execute(
                "SELECT rule_order FROM calibration_rules WHERE rule_version=?",
                (spec.rule_version,),
            ).fetchone()
            order_val = int(existing["rule_order"]) if existing else next_order

            if activate:
                cur.execute("UPDATE calibration_rules SET is_active=0")
            cur.execute(
                """
                INSERT INTO calibration_rules (
                    rule_version, base_qnet_kj_per_kg, ash_penalty_coeff,
                    moisture_penalty_coeff, scale_multiplier, clinker_target_kcal_per_kg,
                    rule_order, is_active, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(rule_version) DO UPDATE SET
                    base_qnet_kj_per_kg=excluded.base_qnet_kj_per_kg,
                    ash_penalty_coeff=excluded.ash_penalty_coeff,
                    moisture_penalty_coeff=excluded.moisture_penalty_coeff,
                    scale_multiplier=excluded.scale_multiplier,
                    clinker_target_kcal_per_kg=excluded.clinker_target_kcal_per_kg,
                    is_active=excluded.is_active
                """,
                (
                    spec.rule_version,
                    spec.base_qnet_kj_per_kg,
                    spec.ash_penalty_coeff,
                    spec.moisture_penalty_coeff,
                    spec.scale_multiplier,
                    spec.clinker_target_kcal_per_kg,
                    order_val,
                    1 if activate else 0,
                    now_ts,
                ),
            )
            new_rev = lock_rev + 1
            next_active = spec.rule_version if activate else active_rule
            cur.execute(
                "UPDATE ledger_meta SET lock_rev=?, active_rule_version=? WHERE meta_key='primary'",
                (new_rev, next_active),
            )
            if activate:
                has_ckpt = cur.execute(
                    "SELECT 1 FROM kiln_checkpoints WHERE rule_version=? AND status='ACTIVE'",
                    (spec.rule_version,),
                ).fetchone()
                if has_ckpt is None:
                    self._insert_checkpoint(
                        cur,
                        spec.rule_version,
                        new_rev,
                        self._stepper.initial_model(spec.rule_version),
                        self._reducer.empty_state(spec.rule_version),
                        now_ts,
                    )
            cur.execute("COMMIT;")
            return new_rev
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def _recompute_active_rule_state(
        self,
        cur: sqlite3.Cursor,
        rule_version: str,
    ) -> tuple[ThermalModelState, HeatAccumulatorState, int]:
        rows = cur.execute(
            """
            SELECT records_json FROM batch_ingest_ledger
            WHERE rule_version=? AND status='COMMITTED'
            ORDER BY rowid ASC
            """,
            (rule_version,),
        ).fetchall()
        all_records: list[ScaledClinkerRecord] = []
        for row in rows:
            all_records.extend(_decode_records(str(row["records_json"])))

        heat_state = self._reducer.reduce_records(all_records, rule_version=rule_version)
        model_state = self._stepper.initial_model(rule_version)
        if all_records:
            grad_acc = self._stepper.accumulate_gradients(all_records, model_state)
            model_state = self._stepper.apply_step(model_state, grad_acc).model_state
        return model_state, heat_state, len(rows)

    @staticmethod
    def _sample_dedup_key(rec: ScaledClinkerRecord) -> tuple[str, str, int, int, str]:
        return (
            rec.rule_version,
            rec.kiln_line_id,
            rec.batch_seq,
            rec.sample_ts,
            rec.sample_id,
        )

    def _load_committed_dedup_keys(
        self,
        cur: sqlite3.Cursor,
        rule_version: str,
    ) -> set[tuple[str, str, int, int, str]]:
        rows = cur.execute(
            """
            SELECT rule_version, kiln_line_id, batch_seq, sample_ts, sample_id
            FROM sample_dedup_ledger
            WHERE rule_version=? AND status='COMMITTED'
            """,
            (rule_version,),
        ).fetchall()
        return {
            (str(r["rule_version"]), str(r["kiln_line_id"]), int(r["batch_seq"]),
             int(r["sample_ts"]), str(r["sample_id"]))
            for r in rows
        }

    def commit_shard_batch(
        self,
        idempotency_key: str,
        shard_id: str,
        records: Sequence[ScaledClinkerRecord],
        expected_lock_rev: int,
    ) -> CommitReceipt:
        """Commit a masked shard atomically with shard-level and sample-level idempotency.

        Retransmission after a broken feed line and re-packaged retries are safe:
        every coal sample is keyed by its canonical identity
        ``(rule_version, kiln_line_id, batch_seq, sample_ts, sample_id)`` in
        ``sample_dedup_ledger``. Samples already accounted for by another committed
        shard are filtered out before recomputation, so a retry can never count the
        same coal sample twice even when it arrives under a new idempotency key or
        inside a different shard split.
        """
        if not idempotency_key.strip():
            raise ValueError("idempotency_key must be non-empty")

        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            existing = cur.execute(
                "SELECT * FROM batch_ingest_ledger WHERE idempotency_key=?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None and str(existing["status"]) == "COMMITTED":
                # Replay returns the checkpoint bound to the original commit lock_rev,
                # keeping the receipt consistent with the official heat consumption
                # even when later shards have advanced the ledger.
                replay_ckpt = self._read_active_checkpoint(
                    cur, str(existing["rule_version"])
                )
                committed_at = cur.execute(
                    """
                    SELECT * FROM kiln_checkpoints
                    WHERE rule_version=? AND lock_rev=? AND status!='ROLLED_BACK'
                    ORDER BY ckpt_id DESC LIMIT 1
                    """,
                    (str(existing["rule_version"]), int(existing["lock_rev"])),
                ).fetchone()
                if committed_at is not None:
                    replay_ckpt = CheckpointSnapshot(
                        ckpt_id=int(committed_at["ckpt_id"]),
                        rule_version=str(committed_at["rule_version"]),
                        lock_rev=int(committed_at["lock_rev"]),
                        step_index=int(committed_at["step_index"]),
                        model_state=_decode_model_state(str(committed_at["model_state_json"])),
                        heat_state=_decode_heat_state(str(committed_at["heat_state_json"])),
                        state_hash=str(committed_at["state_hash"]),
                        status=str(committed_at["status"]),
                        journal_mode=self._journal_mode,
                    )
                cur.execute("COMMIT;")
                return CommitReceipt(
                    idempotency_key=idempotency_key,
                    shard_id=str(existing["shard_id"]),
                    rule_version=str(existing["rule_version"]),
                    lock_rev=int(existing["lock_rev"]),
                    idempotent_replay=True,
                    checkpoint=replay_ckpt,
                    accepted_sample_count=int(existing["record_count"]),
                    deduped_sample_count=0,
                    duplicate_within_shard_count=0,
                )

            lock_rev, active_rule = self._read_meta(cur)
            if expected_lock_rev != lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock conflict: expected {expected_lock_rev}, actual {lock_rev}"
                )

            for rec in records:
                if rec.rule_version != active_rule:
                    raise StaleRuleFenceError(
                        f"Shard {shard_id} sample {rec.sample_id} rule {rec.rule_version} != active {active_rule}"
                    )

            committed_keys = self._load_committed_dedup_keys(cur, active_rule)
            accepted: list[ScaledClinkerRecord] = []
            seen_in_shard: set[tuple[str, str, int, int, str]] = set()
            deduped = 0
            duplicate_within = 0
            for rec in records:
                key = self._sample_dedup_key(rec)
                if key in committed_keys or key in seen_in_shard:
                    if key in seen_in_shard and key not in committed_keys:
                        duplicate_within += 1
                    else:
                        deduped += 1
                    continue
                seen_in_shard.add(key)
                accepted.append(rec)

            now_ts = int(time.time())
            for rec in accepted:
                # UPSERT: a slot released by an earlier retraction is reclaimed rather
                # than colliding with the retained RETRACTED audit row.
                cur.execute(
                    """
                    INSERT INTO sample_dedup_ledger (
                        rule_version, kiln_line_id, batch_seq, sample_ts, sample_id,
                        idempotency_key, shard_id, status, created_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)
                    ON CONFLICT(rule_version, kiln_line_id, batch_seq, sample_ts, sample_id) DO UPDATE SET
                        idempotency_key=excluded.idempotency_key,
                        shard_id=excluded.shard_id,
                        status='COMMITTED',
                        created_ts=excluded.created_ts
                    """,
                    (
                        rec.rule_version,
                        rec.kiln_line_id,
                        rec.batch_seq,
                        rec.sample_ts,
                        rec.sample_id,
                        idempotency_key,
                        shard_id,
                        now_ts,
                    ),
                )

            shard_heat = self._reducer.reduce_records(accepted, rule_version=active_rule)
            new_rev = lock_rev + 1
            cur.execute(
                """
                INSERT INTO batch_ingest_ledger (
                    idempotency_key, shard_id, rule_version, lock_rev,
                    record_count, heat_state_json, records_json, status, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'COMMITTED', ?)
                ON CONFLICT(idempotency_key) DO UPDATE SET
                    shard_id=excluded.shard_id,
                    rule_version=excluded.rule_version,
                    lock_rev=excluded.lock_rev,
                    record_count=excluded.record_count,
                    heat_state_json=excluded.heat_state_json,
                    records_json=excluded.records_json,
                    status='COMMITTED',
                    created_ts=excluded.created_ts
                """,
                (
                    idempotency_key,
                    shard_id,
                    active_rule,
                    new_rev,
                    len(accepted),
                    _encode_heat_state(shard_heat),
                    _encode_records(accepted),
                    now_ts,
                ),
            )

            model_state, heat_state, _ = self._recompute_active_rule_state(cur, active_rule)
            cur.execute(
                "UPDATE ledger_meta SET lock_rev=? WHERE meta_key='primary'",
                (new_rev,),
            )
            ckpt = self._insert_checkpoint(cur, active_rule, new_rev, model_state, heat_state, now_ts)
            cur.execute("COMMIT;")
            return CommitReceipt(
                idempotency_key=idempotency_key,
                shard_id=shard_id,
                rule_version=active_rule,
                lock_rev=new_rev,
                idempotent_replay=False,
                checkpoint=ckpt,
                accepted_sample_count=len(accepted),
                deduped_sample_count=deduped,
                duplicate_within_shard_count=duplicate_within,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def retract_shard(
        self,
        idempotency_key: str,
        reason: str,
        expected_lock_rev: int,
    ) -> RetractionReceipt:
        """Retract a committed late shard and deterministically recompute active rule state."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, active_rule = self._read_meta(cur)
            if expected_lock_rev != lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock conflict on retract: expected {expected_lock_rev}, actual {lock_rev}"
                )

            target = cur.execute(
                "SELECT * FROM batch_ingest_ledger WHERE idempotency_key=? AND status='COMMITTED'",
                (idempotency_key,),
            ).fetchone()
            if target is None:
                raise LedgerNotFoundError(f"Committed shard '{idempotency_key}' not found")

            new_rev = lock_rev + 1
            now_ts = int(time.time())
            cur.execute(
                "UPDATE batch_ingest_ledger SET status='RETRACTED', lock_rev=? WHERE idempotency_key=?",
                (new_rev, idempotency_key),
            )
            # Release the canonical sample slots so a corrected retransmission of the
            # same coal samples can be accepted again instead of being deduped away.
            cur.execute(
                "UPDATE sample_dedup_ledger SET status='RETRACTED' WHERE idempotency_key=? AND status='COMMITTED'",
                (idempotency_key,),
            )
            cur.execute(
                """
                INSERT INTO retraction_audit (idempotency_key, reason, prev_lock_rev, new_lock_rev, created_ts)
                VALUES (?, ?, ?, ?, ?)
                """,
                (idempotency_key, reason, lock_rev, new_rev, now_ts),
            )

            model_state, heat_state, remaining = self._recompute_active_rule_state(cur, active_rule)
            cur.execute(
                "UPDATE ledger_meta SET lock_rev=? WHERE meta_key='primary'",
                (new_rev,),
            )
            ckpt = self._insert_checkpoint(cur, active_rule, new_rev, model_state, heat_state, now_ts)
            cur.execute("COMMIT;")
            return RetractionReceipt(
                retracted_key=idempotency_key,
                reason=reason,
                prev_lock_rev=lock_rev,
                new_lock_rev=new_rev,
                remaining_shard_count=remaining,
                checkpoint=ckpt,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def rollback_to_rule(
        self,
        target_rule_version: str,
        expected_lock_rev: int,
    ) -> RollbackOutcome:
        """Roll back to an earlier rule version and isolate newer/stale shards and checkpoints."""
        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, prev_rule = self._read_meta(cur)
            if expected_lock_rev != lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock conflict on rollback: expected {expected_lock_rev}, actual {lock_rev}"
                )

            target_row = cur.execute(
                "SELECT * FROM calibration_rules WHERE rule_version=?",
                (target_rule_version,),
            ).fetchone()
            if target_row is None:
                raise LedgerNotFoundError(f"Rule version '{target_rule_version}' not found")

            target_order = int(target_row["rule_order"])
            stale_rules = [
                str(r["rule_version"])
                for r in cur.execute(
                    "SELECT rule_version FROM calibration_rules WHERE rule_order > ? OR rule_version != ?",
                    (target_order, target_rule_version),
                ).fetchall()
            ]

            isolated_shards = 0
            isolated_ckpts = 0
            if stale_rules:
                placeholders = ",".join("?" for _ in stale_rules)
                shard_res = cur.execute(
                    f"UPDATE batch_ingest_ledger SET status='ROLLED_BACK' WHERE rule_version IN ({placeholders}) AND status='COMMITTED'",
                    stale_rules,
                )
                isolated_shards = shard_res.rowcount
                cur.execute(
                    f"UPDATE sample_dedup_ledger SET status='ROLLED_BACK' WHERE rule_version IN ({placeholders}) AND status='COMMITTED'",
                    stale_rules,
                )
                ckpt_res = cur.execute(
                    f"UPDATE kiln_checkpoints SET status='ROLLED_BACK' WHERE rule_version IN ({placeholders}) AND status!='ROLLED_BACK'",
                    stale_rules,
                )
                isolated_ckpts = ckpt_res.rowcount

            cur.execute("UPDATE calibration_rules SET is_active=0")
            cur.execute("UPDATE calibration_rules SET is_active=1 WHERE rule_version=?", (target_rule_version,))

            new_rev = lock_rev + 1
            now_ts = int(time.time())
            cur.execute(
                "UPDATE ledger_meta SET lock_rev=?, active_rule_version=? WHERE meta_key='primary'",
                (new_rev, target_rule_version),
            )
            model_state, heat_state, _ = self._recompute_active_rule_state(cur, target_rule_version)
            ckpt = self._insert_checkpoint(cur, target_rule_version, new_rev, model_state, heat_state, now_ts)
            cur.execute("COMMIT;")

            spec = CoalScaleSpec(
                rule_version=str(target_row["rule_version"]),
                base_qnet_kj_per_kg=float(target_row["base_qnet_kj_per_kg"]),
                ash_penalty_coeff=float(target_row["ash_penalty_coeff"]),
                moisture_penalty_coeff=float(target_row["moisture_penalty_coeff"]),
                scale_multiplier=float(target_row["scale_multiplier"]),
                clinker_target_kcal_per_kg=float(target_row["clinker_target_kcal_per_kg"]),
            )
            return RollbackOutcome(
                target_rule=spec,
                prev_rule_version=prev_rule,
                prev_lock_rev=lock_rev,
                new_lock_rev=new_rev,
                isolated_shard_count=isolated_shards,
                isolated_ckpt_count=isolated_ckpts,
                checkpoint=ckpt,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise

    def _active_shard_records(
        self,
        cur: sqlite3.Cursor,
        rule_version: str,
    ) -> tuple[list[ScaledClinkerRecord], list[str]]:
        rows = cur.execute(
            """
            SELECT idempotency_key, records_json FROM batch_ingest_ledger
            WHERE rule_version=? AND status='COMMITTED'
            ORDER BY rowid ASC
            """,
            (rule_version,),
        ).fetchall()
        all_records: list[ScaledClinkerRecord] = []
        keys: list[str] = []
        for row in rows:
            all_records.extend(_decode_records(str(row["records_json"])))
            keys.append(str(row["idempotency_key"]))
        return all_records, keys

    def adjudicate_shift_handover(
        self,
        shift_id: str,
        expected_kiln_lines: Sequence[str],
        expected_lock_rev: int,
        require_certification: bool = False,
    ) -> ShiftHandoverReceipt:
        """Adjudicate a shift handover against the committed whole-shift sample set.

        Official heat consumption is bound to the exact state hash recomputed from
        every committed coal sample of the active rule version.  The decision is
        persisted under ``shift_id``: replaying the same shift returns the original
        adjudication instead of silently adopting a newer checkpoint, so concurrent
        handover callers always observe receipt/official-result correspondence.
        """
        if not shift_id.strip():
            raise ValueError("shift_id must be non-empty")

        cur = self._conn.cursor()
        cur.execute("BEGIN IMMEDIATE;")
        try:
            lock_rev, active_rule = self._read_meta(cur)
            if expected_lock_rev != lock_rev:
                raise OptimisticLockError(
                    f"Optimistic lock conflict on handover: expected {expected_lock_rev}, actual {lock_rev}"
                )

            previous = cur.execute(
                "SELECT * FROM shift_handover_ledger WHERE shift_id=?",
                (shift_id,),
            ).fetchone()
            if previous is not None:
                decision = _decode_handover_decision(str(previous["decision_json"]))
                cur.execute("COMMIT;")
                return ShiftHandoverReceipt(
                    shift_id=shift_id,
                    lock_rev=int(previous["lock_rev"]),
                    decision=decision,
                    idempotent_replay=True,
                )

            all_records, receipt_keys = self._active_shard_records(cur, active_rule)

            coverage_map: dict[str, dict[str, int]] = {}
            for line_id in expected_kiln_lines:
                coverage_map[str(line_id)] = {"active": 0, "masked": 0, "reported": 0}
            for rec in all_records:
                bucket = coverage_map.get(rec.kiln_line_id)
                if bucket is None:
                    # Samples from lines not on this shift's duty roster are ignored
                    # rather than allowed to inflate the official heat consumption.
                    continue
                bucket["reported"] = 1
                if rec.masked or rec.effective_weight <= 0.0:
                    bucket["masked"] += 1
                else:
                    bucket["active"] += 1

            coverage = tuple(
                KilnLineCoverage(
                    kiln_line_id=line_id,
                    reported=bool(bucket["reported"]),
                    active_sample_count=bucket["active"],
                    masked_sample_count=bucket["masked"],
                )
                for line_id, bucket in sorted(coverage_map.items())
            )

            heat_state = self._reducer.reduce_records(all_records, rule_version=active_rule)
            model_state = self._stepper.initial_model(active_rule)
            if all_records:
                grad_acc = self._stepper.accumulate_gradients(all_records, model_state)
                model_state = self._stepper.apply_step(model_state, grad_acc).model_state
            ckpt = self._read_active_checkpoint(cur, active_rule)

            decision = self._handover.adjudicate(
                shift_id=shift_id,
                expected_kiln_lines=expected_kiln_lines,
                coverage=coverage,
                heat_state=heat_state,
                model_state=model_state,
                state_hash=ckpt.state_hash,
                lock_rev=lock_rev,
                receipt_idempotency_keys=receipt_keys,
                require_certification=require_certification,
            )

            now_ts = int(time.time())
            cur.execute(
                """
                INSERT INTO shift_handover_ledger (
                    shift_id, rule_version, lock_rev, state_hash, status,
                    expected_kiln_lines, decision_json, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    shift_id,
                    active_rule,
                    lock_rev,
                    ckpt.state_hash,
                    decision.status,
                    json.dumps(sorted(str(x) for x in expected_kiln_lines), separators=(",", ":")),
                    _encode_handover_decision(decision),
                    now_ts,
                ),
            )
            cur.execute("COMMIT;")
            return ShiftHandoverReceipt(
                shift_id=shift_id,
                lock_rev=lock_rev,
                decision=decision,
                idempotent_replay=False,
            )
        except Exception:
            cur.execute("ROLLBACK;")
            raise
