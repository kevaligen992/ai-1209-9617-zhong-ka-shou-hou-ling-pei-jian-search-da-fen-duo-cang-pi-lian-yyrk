# 架构设计（truckpart_rank_norm）

## 1. 模块分层与有向无环依赖

系统划分为八个职责独立的子包，并通过顶层协调器串联执行，跨模块交互仅经由 `__init__.py`、`contracts.py` 与 `service.py`：

```text
depot_sku_ingest
   │
   ▼
oem_pad_masker ──▶ spare_norm_reducer ──▶ rank_weight_accum
                         │                      │
                         ▼                      ▼
                    stock_skew_fence ◀──────────┘
                         │
                         ▼
                    rank_leaderboard
                         │
                         ▼
                    catalog_wal_ckpt
                         │
                         ▼
                    sku_parity_probe
```

- **depot_sku_ingest**：解析多区域中心仓的配件搜索曝光记录，按 `(depot_id, query_id, slot_idx, sku_code)` 建立唯一排序键，检测缺货补位槽与未来时间戳越界记录。
- **oem_pad_masker**：提取五维精排特征向量，对缺货槽或含非有限哨兵值的槽位施加严格零贡献掩码，并对大基数特征提供锚点平移与方差地板保护。
- **spare_norm_reducer**：采用高位数十进制精度与规范键序进行分片统计量归约，保证单条、微批、合批、乱序及多仓并行聚合结果严格一致，并支持精确的分片延迟撤回。
- **rank_weight_accum**：依据归一化特征与点击标签计算有序梯度累加、坐标/范数裁剪及按步衰减权重更新，排除补位槽的梯度贡献。
- **stock_skew_fence**：评估各区域仓曝光集中度与点击偏斜，按**样本充足度**将防护力度从“轻”到“严”分档，使用有界对数阻尼压缩异常仓放大因子，并为每仓产出写入台账的防护依据；同时维护活跃规则版本栅栏，隔离过期或已回滚版本的分片增量。
- **rank_leaderboard**：在完整曝光集合上计算 `(score, 规范键)` 全序，按各仓样本充足度施加主榜份额上限，超限条目确定性地降位而非丢弃（保住长尾），并强制整批与分段重跑的名次一致，否则拒不出分。
- **catalog_wal_ckpt**：使用 SQLite WAL 模式持久化精排归一化规则表、防护依据、曝光台账与分段补传清单，所有状态变更均在 `BEGIN IMMEDIATE` 事务中核对 `expected_lock_rev`。
- **sku_parity_probe**：执行多模式数值等价性比对（单条、微批、全批、乱序、分片归约与撤回后复原），并借助 `tracemalloc` 验证规模扩大时的内存线性度。

## 2. 数值稳定性与防漂移机制

1. **大基数偏移保护**：针对配件报价、库存批次号或跨仓时效中的大偏置，先以首条有效样本为局部锚点进行平移，再累计一阶与二阶中心矩，避免高位数被低位差异淹没。
2. **补位零贡献约束**：缺货补位槽及哨兵值记录的掩码恒为 `0.0`，不参与均值、方差、缩放输出、softmax 归约分母以及权重梯度计算。
3. **极端尺度指数稳定**：在计算点击概率与仓间偏斜权重时，对对数几率先做最大值平移与边界截断，消除指数上溢或下溢归零导致的 `NaN`。
4. **分片精确撤回**：每个仓库分片持久化其高精度局部一阶和、锚点平移二阶矩与样本计数，撤回时执行精确差值合并，不产生浮点累加残留漂移。

## 2.1 按样本充足度的分仓防护

防护力度由各仓有效样本数与 `sufficiency_reference_samples` 的比值插值得到：

- **样本充足度** `s = min(1, active_count / reference)`；新仓、稀疏仓 `s` 小，成熟/异常仓 `s→1`。
- **偏斜阈值** `cap(s)` 在 `[skew_ratio_cap, 5*cap-4]` 之间插值：样本越少越难被判为异常，避免严管误压长尾。
- **阻尼强度** `alpha(s) = skew_damping_alpha * s`，并再按 `s` 向 `1` 回缩；稀疏仓即便被判异常也只受轻阻尼。
- **主榜份额** `max_depot_share(s)` 同法插值；灌榜需要大量条目，故灌榜仓 `s` 必然高、受严格上限，长尾仓保留全部条目只被确定性降位。
- 每次判定产出 `DepotProtectionBasis`（含 `sample_sufficiency`、`effective_cap`、`rationale` 等），随提交写入 `norm_rules.protection_basis_json` 台账，可逐条审计。

## 2.2 名次稳定与曝光去重

- 名次基于 `(rank_score, 规范键)` 全序，`rank_score` 仅由锁定的活跃规则版本计算；`leaderboard_digest` 绑定该名次表。
- 整批与按任意 `micro_batch_size` 分段重跑得分合并后上限只应用一次，`build_verified` 比对二者摘要，**不一致即抛 `RankingParityError`，不输出任何分数**。
- 曝光台账以 `batch_digest` 为主键，同一批整批或分段重传只入账一次；分段补传清单以 `batch_digest + segment_digest` 去重，重复分段返回 `skipped=true` 且不新增版本。

## 3. 并发控制与版本回滚联动

`catalog_wal_ckpt` 将规则版本号 `norm_version` 与乐观锁修订号 `lock_rev` 绑定。当发生规则回滚时：
1. 在 `BEGIN IMMEDIATE` 事务中验证 `expected_lock_rev`；
2. 恢复目标版本的均值、方差与权重快照并递增 `lock_rev`；
3. 将回滚点之后生成的分片与累积缓存标记为失效；
4. 同步更新 `stock_skew_fence` 中的活跃版本栅栏，阻止后续携带陈旧版本号的异步分片写入。

旧版晚到数据（`norm_version` 不等于活跃版本或已回滚版本）在 `score_batch`、曝光入账与分段登记处一律被 `StaleVersionError` / `LedgerError` 拦截，**既不改变名次也不写入台账**。
