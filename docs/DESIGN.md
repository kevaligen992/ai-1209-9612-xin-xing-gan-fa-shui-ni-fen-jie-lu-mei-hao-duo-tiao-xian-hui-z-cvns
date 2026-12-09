# 系统架构与数值稳定性设计

## 1. 模块分层与单向依赖拓扑

本工程采用七个物理隔离的子包按单向无环拓扑组织，跨子包交互仅通过公开门面 `contracts.py`、`service.py` 与 `__init__.py` 完成：

1. `kiln_feed_stream`（底层接入层）：校验多产线喂煤、生料喂料、分解炉出口温度等原始采样，过滤空值与因果时间截断点之后的未来样本，生成带停窑掩码标记的标准记录与微批切片。
2. `clinker_pad_mask`（尺度与掩码层）：依赖 `kiln_feed_stream.contracts`。将煤质净热值、灰分、水分与喂煤速率映射至标准熟料热耗空间；采用底数与十进制指数分离的浮点规范化方法覆盖极微小到极大热值尺度，防止乘除上下溢；对停窑填充位、空料斗哨兵与非正权重记录执行严格零贡献掩码，并对零方差平稳段提供分母下限保护。
3. `coal_heat_reducer`（归约层）：依赖 `clinker_pad_mask.contracts`。对跨窑线有效样本按规范主键 `(kiln_line_id, batch_seq, sample_ts, sample_id)` 排序后执行分片归约；通过高精度双倍尾数误差补偿累加与固定锚点中心化平方和合并，消除大偏置恒定热耗基底下的精度抵消，保证逐条、微批、合批、乱序与多窑线分片聚合结果严格一致。
4. `calciner_step_update`（模型更新层）：依赖 `coal_heat_reducer.contracts`。基于归约特征与残差计算熟料热耗岭回归梯度，按确定性键序汇聚梯度分片并执行范数裁剪及步长衰减更新，同时记录所属标定版本标记。
5. `ash_scale_fence`（异常与版本围栏层）：依赖 `clinker_pad_mask`、`coal_heat_reducer`、`calciner_step_update` 的公开契约。在灰分或水分剧烈波动时对产线权重做平滑衰减而不产生 `NaN/Inf`；在发生煤质标定规则换版或回滚时，拦截旧版本遗留的累积梯态与中间缓存。
6. `cement_wal_ckpt`（持久化账本层）：依赖 `coal_heat_reducer`、`calciner_step_update`、`ash_scale_fence`。基于 SQLite `WAL` 日志模式管理标定规则表、提交账本表、撤回审计表与模型检查点表；通过 `BEGIN IMMEDIATE` 校验 `expected_lock_rev` 防止并发写覆盖，支持幂等键去重、迟到产线分片撤回后的全量活跃分片确定性重算，以及跨模块标定规则回滚。
7. `kiln_scale_probe`（核验与压测探针层）：依赖前述各层服务，验证五态执行一致性与 `O(N)` 内存与耗时线性扩展特征。
8. `shift_handover`（交班裁定层）：依赖 `coal_heat_reducer` 与 `calciner_step_update` 的公开契约。按当班应到窑线名册裁定 `CERTIFIED` / `PARTIAL` / `REJECTED`，把正式熟料热耗与整班煤样重算得到的唯一 `state_hash` 绑定；缺线时扣留认证而非以零耗充数。持久化与乐观锁由 `cement_wal_ckpt` 在同一 `BEGIN IMMEDIATE` 事务内完成。

## 1.1 煤样级幂等与确定性衰减

- 分片 `idempotency_key` 只能防御同一分片的重复提交，无法覆盖断线补传与中断续跑后的重新分包。账本层新增 `sample_dedup_ledger`，以煤样规范身份 `(rule_version, kiln_line_id, batch_seq, sample_ts, sample_id)` 为主键：提交事务内先剔除已落库或分片内重复的煤样，仅对新增煤样执行全量确定性重算，因此重试永不重复计煤样。
- 灰分/水分围栏的 z 分数衰减若引用运行时累积均值，会使同一煤样的权重依赖提交顺序与分包边界。协调器入库时改为把基线固定为标定目标热值、标准差取当前分片自身值（z 分数对仿射基线保持不变），衰减决策只依赖煤样本身所在分片的内容，从而保证乱序分送、逐条/微批/合批与整班一次核算得到逐样本一致的权重、热耗与拟合系数。

## 1.2 并发交班的串行化与回执绑定

- 协调器以可重入互斥锁串行化所有变更调用（ingest / retract / rollback / handover），配合 SQLite `BEGIN IMMEDIATE` 与 `expected_lock_rev`，杜绝并发线程下内存态与 WAL 检查点错位。
- 分片幂等重放与交班重放都返回**历史锁修订号对应的检查点/决策**而非最新态，使收样回执与正式热耗始终对应同一批煤样；`shift_handover_ledger` 以 `shift_id` 为主键持久化首次裁定，重复或并发交班只回放该结果。

## 2. 跨模块版本回滚联动

当煤质化验室修订或回滚标定规则（`rule_version`）时：
- `cement_wal_ckpt` 在单一事务内切换活跃标定规则，将高版本或失效版本对应的提交分片与检查点隔离为 `ROLLED_BACK`，并更新锁修订号 `lock_rev`。
- `ash_scale_fence` 刷新当前允许通过的规则版本号，拒绝任何携带陈旧版本标签的梯度或统计分片并入。
- `calciner_step_update` 与 `clinker_pad_mask` 同步清空未落盘的临时累积态并重新载入目标版本的基准热值与灰水惩罚系数，确保回滚前后不发生跨版本残余污染。
