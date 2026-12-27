# 策略插件与组合实验

在仓库根目录操作。先列出已有策略，再选择入场、退出和仓位。选多个 ID 会运行笛卡尔积，所有组合共用一次加载的信号。命令不会切换应用配置。

```sh
.venv/bin/python -m experiments.portfolio list
.venv/bin/python -m experiments.portfolio run \
  --entry preopen tail_close_v4 \
  --exit 0_baseline_b2s QC R5 UR \
  --sizing S0_equal_slot_20pct S3_risk_1.6pct+sec45 \
  --start 2022-01-01 --end 2024-12-31 --fee 0.002
```

| 目录 | 决定什么 | 选择方式 |
|---|---|---|
| [entry](entry/strategies) | 取哪组买卖信号，开盘或收盘入场 | --entry |
| [exit](exit/strategies) | 卖点、固定期限、止损、保本、跟踪、滞涨、冷却 | --exit |
| [sizing](sizing/strategies) | 单股仓位、风险预算、同类持仓上限 | --sizing |
| [portfolio](portfolio/engine.py) | 单股交易记录、共享现金、每日净值 | 组合命令 |
| [rotation](rotation/README.md) | 板块轮动、持仓减半与动态收紧 | 独立研究入口和应用选择器 |

## 新增或保留方案

1. 同一类策略各占一个子目录。目录名是唯一 ID，复制现有目录时保留原目录，清除复制来的历史成绩。写入 strategy.json 和 RESULT.md 即可被发现。参数分别见 [EntryPolicy](entry/catalog.py)、[ExitPolicy](exit/catalog.py) 和 [PortfolioSizingConfig](sizing/catalog.py)。
2. 例子是复制 QC 到 QC3，把 quick_cut_pct 设为 -3.0，再执行 `.venv/bin/python -m experiments.portfolio run --exit QC QC3`。此配置只影响研究。保留 `"rule": "QC"` 就可以复用 QC 代码，删除副本里重复的 rule.py 和 browser.js。
3. 日常输出写入 artifacts/ml_champion/strategy_runs/。选定版本的原始报告放入 portfolio/archive，策略目录中记录对照、日期、成本、局限和是否采用。结果差的版本也保留。新 ID 不会自动改变应用交易规则。
4. 旧的 scripts/run_exit_risk_ablation.py 继续支持 --phase dev 或 oos。旧 OOS 报告固定使用 6b，命令行默认候选为 6d，复核旧报告请显式指定 --champion 6b_combo_stag15d_any_ma20。新报告不会覆盖历史文件。

## 编写独立退出逻辑

研究插件可复用现有规则，也可以在自己的目录新增 rule.py。将 strategy.json 的 rule 指向该目录名（Python 标识符）。例如 [QC](exit/strategies/QC/rule.py) 使用价格阈值，[R5](exit/strategies/R5/rule.py) 复用 [UR](exit/strategies/UR/rule.py) 并增加期限。仅在运行相应策略时导入规则代码。导入的 Python 和打包的浏览器代码需来自已审查的本地文件。

```python
def decide(policy, bar):
    if bar.age >= 3 and bar.check < bar.entry:
        return "three_day_loss"
    return None
```

bar 只包含入场价、检查价、持有日数、是否盘前入场和费率。返回退出原因或 None，成交由共用引擎处理。默认还响应原卖点。profit_first 模式在收盘执行，适用于 UR、R5，单独接管退出，不能与原止损叠加。

## 页面插件

[浏览器清单](exit/browser.json) 显式选择 B2S、QC、UR、R5 和自适应止损。各目录 browser.js 是页面实现。修改后运行以下命令，生成静态脚本并验证页面调用。页面当前需要清单中的五组函数，替换实现时须保持函数签名。自适应退出只在应用及浏览器侧使用，固定参数实验无法代替它。

```sh
.venv/bin/python -m experiments.exit.build_browser
.venv/bin/python -m pytest -q tests/test_strategy_plugins.py tests/test_exit_and_risk_execution.py tests/test_rotation_catalog.py
.venv/bin/python scripts/build_static.py
```

## 研究口径

[开发集原始报告](portfolio/archive/dev_2022_2024.json) 为 25 股、100 万元、双边合计 0.20% 的 78 组模拟，使用本地已收盘行情，按各股可用起始日截断。期间为 2022–2024。const_ctrl 是历史审计中按目标平均仓位缩放的辅助对照，未列入这次三种仓位对比。

仅计算已平仓的盈利轮次。期末估值沿用旧引擎的边界结算，可能包含估算卖出费用。R5 和 UR 在收盘检查，QC 在盘前用上日收盘检查，尾盘用当天收盘近似。页面用收益率直接扣费，研究按买卖金额分别扣费。尾盘同价成交、盘前组合使用当日收盘估值分配资金、旧退出与组合引擎中不同成交时点的资金复用均需进一步核对。开发集用于回归与筛选，不能作为实盘预期。
