> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# truckpart_rank_norm

重卡售后零配件搜索打分多仓批量归一与稳态对齐引擎（Python 3.11 纯标准库实现）。

- 异常仓灌榜治理：按各仓样本充足度分档防护，新仓轻管保长尾、成熟异常仓严管压偏斜，判定依据写入台账。
- 名次稳态：同一批曝光整批或分段重跑名次不变、入账不新增；整批与分段对不上即拒不出分。
- 版本隔离：升版/回滚后旧版晚到数据不改名次、不写台账；运行耗时与峰值内存保持线性、不越过现网基线。

## Quick Start (Local Pure Python 3.11)

Zero third-party dependencies — run directly with Python 3.11 standard library:

```bash
# 1. Run full sub-second unit test suite
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src pytest -q

# 2. Probe CLI pipelines and benchmarks directly
PYTHONPATH=src python3 -m truckpart_rank_norm.cli demo
PYTHONPATH=src python3 -m truckpart_rank_norm.cli bench --items 400
PYTHONPATH=src python3 -m truckpart_rank_norm.cli fault-replay

# 3. Start local stdlib HTTP API server
PYTHONPATH=src python3 -m truckpart_rank_norm.cli serve --host 0.0.0.0 --port 8000
```

## 核心能力

- **多仓搜索曝光摄取与未来时间窗拦截**：规范化重卡 OEM / 售后件号与区域中心仓标识，识别缺货补位槽并拦截越过截止时间戳的未来曝光记录。
- **补位槽零贡献掩码与大偏置稳健缩放**：对缺货槽、空槽与哨兵值执行严格零权重掩码；采用首值锚点平移二阶矩与方差下限保护，消除高基数特征消减误差与零方差除零风险。
- **多仓分片归约与单条/微批/合批严格等价**：基于规范化主键排序与高精度十进制/双倍尾数补偿累加，保障单条流式、微批切分、乱序到达与跨仓归约计算结果一致，并支持分片延迟撤回零残留漂移。
- **按样本充足度分档的异常仓防护与主榜归一**：以各仓有效样本充足度插值防护力度，新仓/长尾轻阻尼、成熟异常仓严阻尼；主榜按充足度施加份额上限，超限条目确定性降位而不丢弃；每次判定依据写入台账。
- **名次稳定与曝光入账去重**：整批与分段重跑名次与摘要一致，不一致即拒不出分；同一批曝光整批或分段补传只入账一次，重复分段不新增版本。
- **异常仓点击偏斜门控与规则版本隔离**：对异常高流量仓实施对数比阻尼抑制，防止单仓点击偏斜主导精排权重；对已回滚或过期规则版本执行跨模块状态隔离，旧版晚到数据不改名次与台账。
- **SQLite WAL 账本与乐观锁回滚**：基于 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 实现规则版本变更、幂等请求去重、分片撤回及版本号原子回滚。

## 目录结构

- `src/truckpart_rank_norm/depot_sku_ingest/`：多仓曝光摄取、微批切分、补位标记与时间窗栅栏
- `src/truckpart_rank_norm/oem_pad_masker/`：特征提取、补位零贡献掩码与方差保护缩放
- `src/truckpart_rank_norm/spare_norm_reducer/`：跨仓统计量高精度归约、排列不变性与分片撤回
- `src/truckpart_rank_norm/rank_weight_accum/`：精排权重梯度累积、L2 裁剪与步长衰减
- `src/truckpart_rank_norm/stock_skew_fence/`：异常仓点击偏斜阻尼门控、按样本充足度分档的防护依据与陈旧规则版本栅栏
- `src/truckpart_rank_norm/rank_leaderboard/`：确定性命中主榜归一、单仓份额上限、整批/分段名次等价与对不上不出分
- `src/truckpart_rank_norm/catalog_wal_ckpt/`：SQLite WAL 规则账本、防护依据固化、曝光入账去重、乐观锁提交与原子回滚
- `src/truckpart_rank_norm/sku_parity_probe/`：多模式等价性探针与 `tracemalloc` 内存线性度校验
- `src/truckpart_rank_norm/coordinator.py`、`http_api.py`、`cli.py`：端到端协调器、标准库 HTTP 服务与 CLI

## 快速运行

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
PYTHONPATH=src python3 -m truckpart_rank_norm.cli demo
PYTHONPATH=src python3 -m truckpart_rank_norm.cli bench --items 400
PYTHONPATH=src python3 -m truckpart_rank_norm.cli fault-replay
PYTHONPATH=src python3 -m truckpart_rank_norm.cli serve --host 0.0.0.0 --port 8000
```

## Optional Docker Compose Deployment

Single `app` service container (no external databases or message brokers; maps host `18376` -> `8000`):

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18376/healthz
docker compose down --remove-orphans -v
```
