# 接口与数据契约规范

## 1. 核心领域数据结构

### 1.1 搜索曝光记录 (`DepotSearchImpression`)
- `depot_id: str`：区域中心仓编码（如 `"CN-JN-01"`, `"CN-WH-02"`）。
- `query_id: str`：检索请求流水号。
- `slot_idx: int`：排序展示槽位序号（`>= 0`）。
- `sku_code: str`：重卡零配件 OEM/替换件号（空串或 `"PAD_SLOT"` 视作补位槽）。
- `stock_qty: int`：当前仓可用库存量（`<= 0` 触发补位零掩码）。
- `is_padding: bool`：显式补位标记。
- `query_ts: int`：请求发生时间戳（Unix 秒）；若超过 `window_cutoff_ts`，进入未来时间窗拦截。
- `clicked: int`：点击标签（`0` 或 `1`）。
- `features: tuple[float, ...]`：五维原始特征 `(oem_fit_score, lead_time_hours, tonnage_match, inventory_depth, unit_price_log)`。

### 1.2 分片统计归约 (`DepotStatShard`)
- `shard_id: str`：分片唯一标识。
- `depot_id: str`：所属中心仓。
- `norm_version: int`：生成该分片时绑定的归一化规则版本。
- `valid_count: int`：参与有效统计的非补位样本数。
- `padded_count: int`：被掩码过滤的补位样本数。
- `anchor: tuple[str, ...]`：首条有效样本的十进制字符串锚点。
- `sum_delta: tuple[str, ...]`：相对锚点的一阶高精度偏移和。
- `sum_sq_delta: tuple[str, ...]`：相对锚点的二阶高精度偏移平方和。

### 1.3 规则账本快照 (`NormRuleSnapshot`)
- `norm_version: int`：规则版本递增号。
- `lock_rev: int`：乐观锁单调递增修订号。
- `active: bool`：是否为当前生效版本。
- `means: tuple[float, ...]`：各维特征全局均值。
- `variances: tuple[float, ...]`：各维特征全局方差（受 `variance_floor` 保护）。
- `weights: tuple[float, ...]`：精排线性权重向量。
- `step_index: int`：累计微批更新步数。
- `protection_basis: tuple[dict, ...]`：本次提交固化进台账的各仓防护依据（样本充足度、偏斜比、生效上限、阻尼系数、判定理由），供审计与复现。

### 1.4 仓防护依据 (`DepotProtectionBasis`)
- `depot_id: str`：区域中心仓编码。
- `active_count: int` / `click_count: int`：参与评估的有效曝光数 / 点击数。
- `sample_sufficiency: float`：样本充足度 `min(1, active_count / sufficiency_reference_samples)`。
- `protection_level: str`：防护档位 `none|light|guarded|standard|strict`。
- `effective_cap` / `effective_alpha`：随充足度插值的偏斜比上限与阻尼强度。
- `damping_factor` / `is_outlier`：最终阻尼系数与是否判为异常仓。
- `rationale: str`：可读判定理由（含样本数与阈值），写入台账。

### 1.5 榜单条目 (`LeaderboardEntry`)
- `rank: int`：1 起的名次，全批**唯一且稳定**。
- `click_prob` / `base_score` / `depot_damping` / `share_penalty` / `rank_score`：打分与防护分量。
- 名次由 `batch_digest` 绑定：同一批曝光无论整批或分段重跑，`leaderboard_digest` 与名次完全一致。

## 2. CLI 命令规范

- `python3 -m truckpart_rank_norm.cli demo`：运行多仓摄取、掩码、分片归约、权重更新、SQLite WAL 提交及回滚演示，输出 JSON 报告。
- `python3 -m truckpart_rank_norm.cli bench --items N`：构造 `N` 条多仓曝光数据，执行等价性检验与 `tracemalloc` 内存线性度探针，输出 JSON 指标。
- `python3 -m truckpart_rank_norm.cli fault-replay`：复现未来时间窗越界、大基数偏置、补位污染、异常仓灌榜、分段补传重放、并发乐观锁冲突、幂等重复提交、分片撤回、规则回滚及旧版晚到数据拦截等故障场景。
- `python3 -m truckpart_rank_norm.cli serve --host 0.0.0.0 --port 8000`：启动标准库 `ThreadingHTTPServer`。

## 3. HTTP API 端点规范

- `GET /healthz`：健康检查，返回 `200` 与 `{"status": "ok", ...}`。
- `GET /routes`：列出所有已注册路由及 HTTP 方法。
- `POST /api/v1/batches/score`：提交多仓检索曝光微批，执行掩码、归约、按样本充足度分档的偏斜阻尼、榜单归一，返回 `leaderboard`、`protection_basis`、`exposure_recorded`。若整批与分段名次对不上，返回 `500 {"error": "ranking_parity_violation"}` 且不出分。
- `POST /api/v1/ledger/commit`：提交规范化统计与权重更新，校验 `expected_lock_rev` 与 `idempotency_key`；防护依据随版本写入台账。
- `POST /api/v1/ledger/commit-segments`：同一批曝光分段补传，合并后一次性入账；可多次调用逐段上传（共享 `batch_id`），集齐后才提交；重复分段返回 `replayed=true, skipped=true`，入账不新增。
- `POST /api/v1/ledger/rollback`：回滚至历史 `target_version`，隔离陈旧分片与累积缓存。
- `GET /api/v1/ledger/state`：查询当前活跃规则版本、`lock_rev`、已登记分片、防护依据与曝光台账。
- `GET /api/v1/probe/parity`：执行即席多模式一致性校验证明并返回误差摘要。
- 未知路径统一返回 `404` JSON 错误体 `{"error": "not_found", "path": ...}`。
