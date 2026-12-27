# 板块轮动策略目录

从仓库根目录运行。带星号的是本地应用配置。查看列表、检查和切换配置都不依赖行情库。

```sh
.venv/bin/python -m experiments.rotation list
.venv/bin/python -m experiments.rotation check
.venv/bin/python -m experiments.rotation run A_baseline half_trim_v1 half_only --end 2026-12-24
```

## 在哪里改

| 文件 | 用途 |
|---|---|
| [strategies](strategies) 下的各个目录 | 目录名是唯一 ID。strategy.json 声明规则，RESULT.md 记录选择理由与限制，原始指标用 JSON 保存 |
| [catalog.py](catalog.py) | 自动发现策略，校验参数，实现弱势判断和开仓比例，限制应用可选范围 |
| [groups.json](groups.json) | 板块定义和股票归属的唯一编辑入口 |
| [engine.py](engine.py) | 研究用板块计算、模拟成交、组合净值与旧实验报告 |
| [cli.py](cli.py) | 查询、选择、验证和运行 |
| [rotation.json](../../src/forecast_log/rotation.json) | activate 生成的当前策略和板块映射。Python 与 Worker 共用，随应用追踪。请勿手改 |

## 选择应用策略

当前 [half_trim_v1](strategies/half_trim_v1/RESULT.md) 保留原应用的半仓规则。下列第一条命令关闭轮动，第二条恢复。每次只执行需要的那一条，随后重启本地进程。切换不会部署，也不会因研究排名而自动发生。

```sh
.venv/bin/python -m experiments.rotation activate A_baseline
.venv/bin/python -m experiments.rotation activate half_trim_v1
```

关闭只影响轮动，其他应用风控仍在。半仓用 API 字段 `entry_size_mult=0.5` 表达，`entry_blocked` 表示禁止开仓。兼容历史的 `champion.rot_entry_block` 数组仍代表开仓弱势条件。应用对运行时策略有固定的动作支持范围，研究专用配置无法直接启用。

## 增加策略

1. 复制 [half_only](strategies/half_only) 到新 ID 目录，删除复制来的旧成绩，重写 RESULT.md。保留旧策略目录和数据。
2. 在 strategy.json 选择 research 类型。参数见 RotationVariant，支持禁买、半仓、排名过滤、持仓转弱收紧、一次性减仓和排序优先级。已有动作的组合无需修改入口。要增加新交易动作，扩展公共模拟器和测试。目录不会动态执行任意 Python 文件。
3. 用 list 检查发现情况，run 后跟一个或多个 ID。默认从本地数据库重新算已收盘信号。可指定 --start、--end 和 --fee 0.004。输出在 artifacts/ml_champion/rotation_runs/，每次新建带时间的 JSON。把选定的报告连同输入口径、基线、日期、未通过原因或待验证点放回策略目录。历史 ID 已有成绩时，新参数用新 ID。
4. 晋级前对照应用与研究的逐笔交易、费用、退场顺序和极端行情，再补 Python、Worker、浏览器三端测试。若应用需要新动作，先实现执行与展示，再扩展 runtime_config 的支持范围。修改板块映射后也需要重新生成当前配置。
5. 运行下列检查。代码、策略配置、说明和选定报告纳入 Git。缓存、数据库和临时批量输出留在本地。

```sh
.venv/bin/python -m pytest -q tests/test_rotation_catalog.py tests/test_exit_and_risk_execution.py
.venv/bin/python scripts/build_static.py
```

## 历史结果

[2026-12-25 原始汇总](../../artifacts/ml_champion/sector_rotation_verify.json) 使用 25 股历史缓存，24 股含 12 月 25 日未收盘行。七个方案各有六个窗口。A 是研究基线，B 为硬轮动，C1 至 C5 为软轮动。各目录 result.json 按原始 ID 拆分。保留未通过和未采用的方案以便比较。

[12 月 27 日研究对照](archive/closed_2026-12-24.json) 由本地数据库重建已收盘信号，采用 100 万初始资金和双边合计 0.20% 费用。研究引擎用当日收盘判断和成交，存在时点偏差。部分减仓按成交腿计数。应用与模拟器的止损和交易顺序尚未逐笔对齐，收益不能视作应用实绩。

```sh
.venv/bin/python -m experiments.rotation run A_baseline half_trim_v1 half_only C3_soft_blk_trim50 C5_soft_half_t30_and --end 2026-12-24
.venv/bin/python scripts/verify_sector_rotation.py legacy --snapshot
.venv/bin/python -m experiments.rotation.archive.replay
```

后两条仅用于有原始本地缓存的历史复核。通过固定摘要验证输入。旧脚本无参数调用仍运行七方案报告，改为重算已收盘数据并写入 rotation_runs/legacy.json。旧报告沿用 2026 年的固定窗口，其他时间请用 run。详见[临时实验归档](archive/README.md)。
