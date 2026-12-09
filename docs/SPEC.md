# 领域契约与接口规范

## 1. 核心数据契约

### 1.1 窑线喂煤采样 (`KilnFeedSample`)
- `sample_id: str` — 采样唯一编号
- `kiln_line_id: str` — 窑线编号（如 `"K1"`, `"K2"`, `"K3"`）
- `batch_seq: int` — 窑线批次序号
- `sample_ts: int` — 采样时间（Unix 秒）
- `coal_flow_tph: float` — 分解炉喂煤量（吨/小时）
- `raw_meal_tph: float` — 生料喂料量（吨/小时）
- `qnet_ar_kj_kg: float` — 收到基低位发热量（kJ/kg）
- `ash_pct: float` — 灰分百分比 `[0, 100)`
- `moisture_pct: float` — 全水分百分比 `[0, 100)`
- `calciner_temp_c: float` — 分解炉出口温度（摄氏度）
- `sample_weight: float` — 采样权重；`<= 0` 或哨兵值视为无效
- `is_padding: bool` — 停窑/空料斗补齐槽位标记
- `rule_version: str` — 采样绑定的煤质标定规则版本

### 1.2 因果窗与掩码规则
- 任意归约计算必须指定 `window_cutoff_ts`；满足 `sample_ts > window_cutoff_ts` 的记录一律视为未来窗穿越样本予以剔除。
- 满足 `is_padding=True`、`sample_weight <= 0`、`coal_flow_tph <= 0`、`raw_meal_tph <= 0` 或命中哨兵值（`-9999.0`、`-999.0`、`-1.0`）的槽位，掩码权重强制置 `0.0`，不计入有效样本数、加权均值、中心化二阶矩与回归梯度。

### 1.3 标定规则与检查点状态
- `CalibrationRule`：`rule_version`, `base_qnet_kj_per_kg`, `ash_penalty_coeff`, `moisture_penalty_coeff`, `scale_multiplier`, `clinker_target_kcal_per_kg`。
- `KilnCheckpoint`：`ckpt_id`, `rule_version`, `lock_rev`, `step_index`, `weights`, `sample_count`, `total_weight`, `mean_heat`, `sum_sq_dev`, `state_hash`, `status`。

## 2. HTTP API 路由清单

- `GET /healthz` — 返回服务健康状态、当前 `rule_version` 与 `lock_rev`。
- `GET /routes` — 返回已注册 API 路由列表。
- `GET /api/v1/calciner/state` — 返回当前活跃标定规则、模型权重、累计热耗统计与检查点哈希。
- `GET /api/v1/calciner/parity` — 运行五态等价性核验并返回最大绝对偏差。
- `POST /api/v1/calciner/ingest` — 提交一个带 `idempotency_key` 与 `expected_lock_rev` 的窑线采样分片并更新回归参数。
- `POST /api/v1/calciner/retract` — 按 `idempotency_key` 撤回已提交的迟到分片并触发活跃分片确定性重算。
- `POST /api/v1/calciner/rules/rollback` — 回滚至目标 `rule_version` 并隔离高版本状态与缓存。
- `POST /api/v1/calciner/shift-handover` — 按 `shift_id`、`expected_kiln_lines` 与 `expected_lock_rev` 裁定交班结果，返回与整班煤样同一 `state_hash` 绑定的 `CERTIFIED` / `PARTIAL` / `REJECTED` 决策。
- 其余未知路径一律返回 HTTP `404` 及标准 JSON 错误体。

## 2.1 煤样级幂等去重契约

- 每个煤样以规范身份 `(rule_version, kiln_line_id, batch_seq, sample_ts, sample_id)` 落库于 `sample_dedup_ledger`，与分片 `idempotency_key` 解耦。
- 断线补传、中断续跑后重新分包、或同一煤样以新的 `idempotency_key` 重试时，已计入的煤样在提交事务内被剔除（计入 `deduped_sample_count`），**绝不重复计入** `active_count`、加权均值、二阶矩与回归梯度。
- 同一分片内重复出现的规范键只计一次，重复数计入 `duplicate_within_shard_count`。
- 撤回分片会把其占用的煤样槽位置为 `RETRACTED` 并释放，允许修正后的同批煤样重新提交；规则回滚则把对应槽位置为 `ROLLED_BACK` 隔离。
- 幂等重放返回**原始提交锁修订号对应的检查点**（而非当前最新检查点），保证旧回执与正式热耗始终描述同一批煤样。

## 2.2 交班裁定契约

- 交班必须声明当班应到窑线 `expected_kiln_lines`；裁定器按各窑线的有效（非掩码）样本覆盖度决策：
  - `CERTIFIED`：所有应到窑线均有有效样本，可发布正式熟料热耗。
  - `PARTIAL`：存在缺失窑线，仅返回临时结果并**扣留正式认证**，缺失窑线不得被当作零耗/低耗计入。
  - `REJECTED`：无任何窑线产出有效样本，无结果可交。
- `require_certification=true` 时非 `CERTIFIED` 直接报错（HTTP 400）。
- 同一 `shift_id` 的重复交班请求返回首次持久化的裁定结果（`idempotent_replay=true`），并发交班不会把后续检查点混入既有回执。
- 非当班窑线名册内的样本不参与该班次的正式热耗核算。

## 3. CLI 子命令规范

- `demo`：执行全流程演示并输出 JSON 汇总。
- `bench --items N`：执行规模探针并输出线性时间与峰值内存 JSON。
- `fault-replay`：回放极端尺度、大偏置、未来窗穿越、掩码污染、乱序分片、迟到撤回与规则回滚等故障用例。
- `serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。
