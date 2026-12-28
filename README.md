# forecast-log

Point-in-time market forecasting, cross-asset signal validation, gated LLM agent evaluation, and multi-agent policy simulation—built with strict anti-leakage cutoffs (`as_of`) so every probability and signal is scored against out-of-sample reality.

## 策略研究

[策略插件与组合实验](experiments/README.md) · 查看可用组合 `.venv/bin/python -m experiments.portfolio list`。

[板块轮动策略目录](experiments/rotation/README.md) 收录各方案的配置、实验结果、未启用原因和切换命令。运行 `.venv/bin/python -m experiments.rotation list` 查看当前选择。

## Quick Start

```bash
make            # Creates .venv, downloads data/forecast.db, starts http://127.0.0.1:8731/
```

`data/forecast.db` is published as an overwritten release asset on [`data-latest`](https://github.com/abenoharukas/forecast-log/releases/tag/data-latest) (never committed to git history) and ships pre-populated with 35 market & forced-flow series (34 OHLCV indices/ETFs/FX/commodities + `CN_RZRQ.EM` A-share margin balance), 4 signal markets (`spy`, `qqq`, `ssec`, `ndx`), pure-NumPy dual-mode AI ensemble weights (`src/forecast_log/models/*.npz`), historical news + multi-model LLM forced-flow attributions, and evaluation runs.

| Command | Description |
|---|---|
| `make` / `make dev` | Start local dashboard server on port `8731` (`make dev PORT=9000` to override) |
| `make refresh` | Incrementally fetch latest Yahoo Finance / Tonghuashun Fuyao / EastMoney RZRQ bars across all 35 symbols and recompute local signals |
| `make test` | Run the offline test suite (`pytest -q`, no network or API keys needed) |
| `make cf-supabase-deploy` / `make cf-supabase-reseed` | Build static assets + incremental sync (or full truncate-and-reload) to **Supabase Postgres** + deploy **Cloudflare Worker** |
| `make supabase-sync` / `make supabase-reseed` | Incremental sync / full reseed to **Supabase Postgres** only (no Worker deploy) |
| `make cf-worker-deploy` / `make cf-worker-dev` | Deploy **Cloudflare Worker** & static assets only (no DB sync) / run local Worker on `8787` |
| `make cf-d1-deploy` / `make cf-d1-reseed` | Legacy **Cloudflare D1** incremental deploy / full reseed |
| `make gh-db-pull` / `make gh-db-pull-force` / `make gh-db-push` | Pull / force-pull / overwrite-push `data/forecast.db` on GitHub Release `data-latest` |
| `make status` / `make stop` / `make help` | Check or stop local server on `PORT`, or print grouped command list |

## Pages & Features

### 1. Cross-Asset Pre-Open Signals (`/`, `/spy`, `/qqq`, `/a-shares`)

Evaluates strictly pre-open (`T-1` closed bars -> day `T` open entry -> `T+2` / `T+4` close settlement) buy and sell calls across S&P 500 (`SPY`), Invesco QQQ (`QQQ`), and next-day Shanghai Composite (`000001.SS`) via a pure-NumPy dual-mode AI ensemble and 9-switch domain rules (`web/points.html`, `highfreq.py`, `champion.py`, `sniper.py`, `cross.py`, `china.py`).

![Cross-Asset Pre-Open Signals](docs/screenshots/signals-ndx.png)

- **Method**: Pairs a **High-Frequency Mode** (`高频模式`: V6.2 100% zero-news forced-flow, cross-asset `FUSED` regime & Kronos-inspired meta-ensemble combining hierarchical binary spherical candlestick quantization `BSQ`, VWAP/turnover center-of-gravity microstructure, strictly `T-2` aligned A-share margin forced-deleveraging `CN_RZRQ.EM`, cross-asset correlation edge-density Schmitt-trigger hysteresis `FUSED` + `Qlib158 VSUMD5` shrinking-volume apathy gate, US isolated Day-1 short-crowding confirmation, A-share dividend-vs-growth style/breadth gating, stationary domain priors, L2 logistic, histogram GBDT, 5-path bagged multi-task SiLU MLPs, and multi-path uncertainty LCB) and an **Ultra-Low-Frequency Sniper Mode** (`低频模式`: V4 `3.2x` false-positive-penalized precision ensemble targeting extreme oversold/rescue setups) with 9 orthogonal pre-open switches (`^TNX`, `DX-Y.NYB`, `HYG/TLT`, `^VIX` composite, `CPI`/`NFP` windows, `^TNX`/`USO`/`^SKEW`/open-gap vetoes, role-split $S_5 \times \text{Vol Z20}$, National Team ETF `Z20`, and inverse-ETF short-volume `Z20`), deterministic Quarter-Kelly Volatility-Targeted Risk Wall with 4-tier Sharpe Decay State Machine (`risk_wall.py`), and 4-family forced-flow news attribution (`inefficiency.py`, strictly isolated from model scores), running 100% in pure NumPy at zero PyTorch/GBDT runtime cost.
- **Controls**: Toggle **High-Frequency (`高频模式`)** vs. **Low-Frequency (`低频模式`)** (`?mode=low`) or customize the **9 US / 9 A-share switches** in `factors ▾` (`ctxbar.js`), switch `SPY` / `QQQ` / `000001.SS`, inspect point-in-time AI probabilities (`P(5d↑)`, `P(TP)`), cross-asset metrics, Polymarket odds, and `DeepSeek × Qwen` forced-flow mechanism audits on any arrow (`#signal-popover`), or debate `BUY` / `SELL` / `HOLD` in the AI group chat (`group_chat.py`).
- **Benchmark**: Under strict `2015–2026` purged walk-forward validation, **High-Frequency Mode V6.2** (`highfreq_v6.npz`) reaches `73.3%` 5-day `BUY` precision on `SPY` (`307` calls, `81.8%` d3/d5, `+0.85%` avg 5d), `72.5%` on `QQQ` (`280` calls, `82.5%` d3/d5, `+1.48%` avg 5d), and `75.6%` on `000001.SS` (`172` calls, `84.3%` d3/d5, `+1.10%` avg 5d)—with `72.4%–74.9%` combined `BUY+SELL` precision—while **Low-Frequency Mode V4** (`sniper_v4.npz`) reaches `81.6%` on `SPY` (`38` calls, `92.1%` d3/d5), `81.5%` on `QQQ` (`27` calls, `96.3%` +1.2%/close TP), and `71.4%` on `000001.SS` (`35` calls, `82.9%` d3/d5).

### 2. `VXN` Volatility Analogue Intervals (`/vxn`)

Plots non-parametric historical analogue forecasts and conditional 10%–90% intervals for CBOE NASDAQ-100 Volatility (`^VXN`) across horizons `h = 0..7` trading sessions (`web/index.html`, `estimate.py`, `backtest.py`).

![VXN Multi-Horizon Analogue Intervals](docs/screenshots/vxn-intervals.png)

- **Method**: Matches each session strictly within past history on standardized 5/21/252-day returns, distance to the 252-day median, CBOE term structure (`^VIX9D / ^VIX3M`), and vol-of-vol (`^VVIX`), aligning every `h`-step forecast on its target resolution date rather than origination date.
- **Controls**: Step through horizons `h = 0` to `h = 7`, switch lookback windows (`3M`, `1Y`, `5Y`, `All`), and inspect resolved vs. pending calls in the side-by-side horizon error ledger.
- **Benchmark**: Conditional 10%–90% bands maintain `80%` empirical coverage across ~3,950 sessions and separate next-day tail-move regimes (`8.6% -> 13.0% -> 28.4%` across narrow / medium / wide bands), whereas point medians barely edge a random walk (`8.5%` vs. `8.9%` at `h = 7`).

### 3. Gated Research Agent & Scoreboard (`/agent`)

Benchmarks tool-using LLM forecasters and statistical baselines under a hard point-in-time anti-leakage gate (`web/agent.html`, `src/forecast_log/agent/`).

![Agent Evaluation Scoreboard](docs/screenshots/agent-eval.png)

- **Method**: Runs an 8-step agent loop over 7 `AsOf`-gated tools (`price_history`, `series_stats`, `base_rate`, `analogue_forecast`, `search_news`, `read_doc`, `market_implied`) where any post-cutoff access raises `LookAheadError`, pooling multi-run probabilities in log-odds space.
- **Controls**: Toggle `DeepSeek` (`deepseek-chat`, `deepseek-flash`, `deepseek-v4-pro`, plus `blind` no-tool ablation) and `Qwen` (`qwen3.8-flash`) suites, and filter the per-question exam paper by `Actual` historical outcome vs. `AI result` (`✓`, `~`, `✗`).
- **Benchmark**: On shared questions (`n = 74`), `deepseek-chat` with gated tools (`Brier 0.1830`, `ECE 0.037`) matches the statistical analogue (`0.1830`) and beats its own tool-removed `blind` run (`0.2273`), confirming forecasting skill comes from gated evidence retrieval rather than model priors.

### 4. Multi-Agent Policy & Macro Shock Simulator (`/sim`)

Simulates cross-asset shock transmission across US (`^NDX` / `^VXN`) and China A-share (`000001.SS` / `RV20`) markets via explicit 5-state clearing equations (`web/sim.html`, `sim.py`).

![Policy & Macro Shock Simulator](docs/screenshots/sim.png)

- **Method**: Four heterogeneous institutional mandates submit bounded order flows (`[-1, +1]`, never target prices) into a 5-state clearing engine featuring endogenous Kyle's $\lambda$ liquidity, regime-switching stock-yield sensitivity, and Ornstein-Uhlenbeck volatility relaxation, gated at `16:15 ET` (US) and `15:05 CST` (A-shares).
- **Controls**: Switch `^NDX` and `000001.SS`, select date-agnostic policy archetypes or adjust 6 macro shock sliders, compare `rule` / `homogeneous` ablation / live `llm` (`DeepSeek × Qwen`) actor backends, and replay relative anchors or 252-day historical extremes over `3` / `5` / `10` sessions.
- **Benchmark**: Across `488` macro events (`FOMC`, `CPI`, `NFP`), heterogeneous mandates lift event-day directional hit rate to `57.4%` (vs. `54.7%` homogeneous) and calibrate 5-day volatility propagation (`Brier 0.2467–0.2483`, `ECE <= 0.010`), while unshocked 5-day equity drift remains near coin-flip (`Brier 0.2506`).

<a id="market-isolation"></a>
## A 股个股与 QQQ 的策略隔离

两个市场共用 `web/points.html` 看板，各自决定如何交易。此前两者都走 `computeAiMergedSignals`，调整个股熊市买点过滤时，共用分支也放行了 QQQ 的普通高频买点。即使预测模型没有变化，实际成交和收益也会变化。

| 范围 | 信号与执行 | 维护边界 |
|---|---|---|
| A 股个股 | `stock_signals.py` 与 `deploy/stock_signals.mjs` 生成信号，按个股规则执行 | 保持 Python/JS 一致。T+1、涨停不追、跌停顺延、缩量突破拦截和板块风控限定在适用标的 |
| QQQ 高频默认 | `resolveChampionFlags` 选择 `fixedFiveSignals`，直接使用 `champion.buy_flag` | 开盘买入，含当天第 5 个交易日收盘卖出。持仓期间不重复买入，忽略中途卖点，未收盘不算已平仓 |
| QQQ 动态退出对照与低频模式 | 仍复用 `computeAiMergedSignals` | 改动个股参数时必须限定作用范围，保留 QQQ 原有行为。切换对照不得覆盖个股的入场设置 |

QQQ 看板上，点击策略卡片或“选用”即可切换 K 线买卖点。蓝框和“✓ 已选”表示当前策略。第一张卡跟随下方执行方式，只有固定五日模式会标“到期卖”。高频和低频模式的第二张卡“按 AI 建议一买一卖”直接跟随对应频率的原始模型买卖点，持仓中忽略重复买点，不设持有期限或额外止损。未平仓收益按区间末收盘价估算，胜率只统计已平仓交易。

第二张卡的 K 线逐日显示模型原始 BUY 和 SELL，持仓期间的买点、空仓期间的卖点也会保留。顶部显示最新交易日的信号和最近一次 BUY、SELL 日期。图内次数统计全部原始信号，买卖方向按钮只过滤箭头。密集信号逐个画箭头，间隔标字，可悬停查看日期和模拟成交状态。

第一、三、四、五张卡画各自的模拟成交。后三张共用第一张卡的候选买点，持仓时不重复买。不限期见红从次日开始检查收盘净盈利，5 日内见红允许开盘买入当天收盘止盈，见绿即跑按所选止损线或卖点退出。选止损阈值会同时选中“见绿即跑”。同日开盘买入、收盘卖出保留上下两个箭头，点卖出箭头可核对入场日、出场原因和价格。

选策略卡或时间按钮时，按当前回测区间从空仓开始。缩放、平移只改变观察范围，成交箭头保持原日期，第二张卡的模拟成交随图更新，原始信号保持不变。点击“按图回放”可按当前视野重新起算。填写“空仓起点”并点“从这天回放”可固定从指定日期回放至最新交易日，遇休市从下一交易日开始。切卡保留指定起点，点击“按图回放”或时间按钮解除固定。

**验收方法**　修改前后使用同一份行情、信号、区间和费用。分别检查买卖日期、成交价、退出原因、仓位、已平仓笔数和净收益。切换 A 股个股 → QQQ → A 股个股，核对按钮、箭头、持仓提示和收益卡。QQQ 的五日预测允许信号重叠，交易回放只在空仓时买入，每轮扣 0.20%。比较死拿时使用相同入场时点，标明基准是否扣费。

运行 `.venv/bin/python -m pytest -q tests/test_strategy_plugins.py tests/test_exit_and_risk_execution.py`。修改共享动态退出逻辑时，另用固定的 `/api/cross/qqq` 快照回放高频和低频、开盘和尾盘各模式，检查未授权的变化。

## Active Strategies & Factors (正在生效的策略与因子总表)

所有预测信号严格遵守**盘前零未来函数契约**（交易日 `T` 开盘前仅读取 `bar.date < T AND is_closed = 1` 的已收盘序列 + `Open[T]` 开盘跳空，按 `Open[T] -> Close[T+2] / Close[T+4]` 结算；模型推理 **100% 纯 NumPy、0 条文字新闻入模**）：

### 1. 双模预测策略（看板右上角一键切换）

| 模式 | 现役版本与权重 | 出手频率与样本外胜率 (`2015–2026` OOS) | 核心决策机制 |
|---|---|---|---|
| **高频模式（默认）** | **`V6.2`** (`highfreq_v6.npz`, `highfreq.py`) | **`SPY 73.29%`** (`307` 次, d3/d5 `81.76%`) · **`QQQ 72.50%`** (`280` 次, d3/d5 `82.50%`) · **`A股上证 75.58%`** (`172` 次, d3/d5 `84.30%`) | **Stage-1**（9 开关规则 + 美股零宏观否决下的极端超卖洗盘救援 `rsi2<=-0.85 \| s5<=-1.40`）→ **Stage-2**（平稳先验 + `L2 LR` + `Depth-2 HistGBDT` + `5` 路多任务 `SiLU MLP` + **Kronos 球面离散 K 线词元 `BSQ`** + `V4/V3` 底层概率融合，按预测标准差做 **置信下界惩罚 `LCB`**）→ **Stage-3**（三道专项硬门控：A 股红利抱团否决、美股 `SPY` 首日做空拥挤确认、中美统一 `FUSED` 跨资产共振锁死 + `VSUMD5` 缩量死水否决） |
| **低频模式（可选）** | **`V4`** (`sniper_v4.npz`, `sniper.py`) | **`SPY 81.58%`** (`38` 次, d3/d5 `92.11%`) · **`QQQ 81.48%`** (`27` 次, TP `96.30%`) · **`A股上证 71.43%`** (`35` 次, d3/d5 `82.86%`) | `4×SniperPrecisionNet + 4×LightGBM + 4×XGBoost`（`3.2x–3.5x` 假阳性重罚损失 + 尾部精确率排序），仅在极端抛售衰竭与做空拥挤/国家队爆量护盘共振（历史 `q96.5–q98.5` 分位）时亮灯 |

### 2. 正在生效的 6 大类入模因子（纯数值行情与日历）

1. **全球宏观与跨资产底座（中美共用，`cross.py`）**：
   - `10Y` 美债收益率 `^TNX`（`f1_tnx20`, `f2_tnx5`, `tnx_d5`；**5 日急升 `>= +15bp` 一票否决**）
   - 美元指数 `DX-Y.NYB` 20 日涨跌（`f3_dxy20`）、高收益债信用利差 `HYG/TLT`（`f4_hygtlt20`, `hyg_tlt_r5`）、`^VIX` 一年中位偏离（`f5_vix_off`）及五因子等权复合分（`comp5`, `comp5_pct`）
   - 原油 `USO` 20 日涨幅（`uso_r20`；**`>= +12%` 能源通胀一票否决**）、黄金 `GC=F`（`gold_r20`）、美股等权广度 `RSP/SPY`（`rsp_spy_r20`）、科技相对强弱 `QQQ/SPY`（`qqq_spy_r20`）
2. **期权波动率期限结构与反向 ETF 做空拥挤度（美股主力 + A 股做空确认）**：
   - `^VIX` `Z20`（`vix_z20`）、短端倒挂 `^VIX9D/^VIX`（`vix_short`）、`^VIX/^VIX3M`（`vix_term`）、恐慌冲顶回落拐点（`vix_revert1`）、波动率之波动率 `^VVIX Z20`（`vvix_z20`）
   - 期权尾部黑天鹅偏度 `^SKEW`（`skew_z252` 连续特征 + **`^SKEW >= 145` 买点一票否决**）
   - **美股四大反向做空 ETF 拥挤度 `short_z20_us`**：`(SH + 2×SDS + PSQ + 2×QID) / (SPY + QQQ)` 成交额 20 日对数 Z 分数（买侧提供逼空燃料与 `SPY` 首日 `>= +0.30` 确认；卖侧 `>= +1.0` 提供放量做空确认）
3. **A 股专属本土资金面、护盘与风格广度因子（`china.py`, `highfreq.py`）**：
   - **国家队四大宽基爆量护盘**（`huijin_mean_z20`, `huijin_trig`）：`510300.SS` / `510050.SS` / `510500.SS` / `159919.SZ` 相对上证成交占比 `mean(Z20) >= +1.5` 触发买点并自动禁空
   - **沪深京两融被迫去杠杆**（`rz_chg5_z`, `rz_chg20_z`）：东方财富全市场融资余额 `CN_RZRQ.EM`，严格按 **`T-2` 次晨披露零泄漏对齐**的 5 日 / 20 日缩减 Z 分数
   - **红利 vs 成长避险抱团差**（`div_growth_r20`）：红利 ETF `510880.SS` 减创业板 ETF `159915.SZ` 20 日收益（超过事前 `q75` 分位触发熊市避险抱团否决）
   - **沪深广度与海外中国资产**：沪深强弱差 `sh_sz_r20`、深成指量能 `sz_vol_z20`（`399001.SZ`）、隔夜 `FXI` / `ASHR` 收益、人民币汇率 `CNY=X` 20 日趋势（`cny_r20`）
4. **K 线微观解剖、VWAP 成交重心与 Kronos 球面离散词元（`ml_train_v6_kronos.py`）**：
   - 波动率归一化动量与回撤：`s3, s5, s10, s20, r60, dd20, dd60, dist200_z, rsi2, rsi5, bb_z20, vol_z20`
   - K 线微观承接：收盘位置 `clv`、上下影线 `lower_wick / upper_wick`、**量能加权影线承接差 `vol_wick_diff`**、**5 日/20 日成交重心偏离 `vwap5_z / vwap20_z`**、振幅压缩 `range_comp5`、无量阴跌惩罚 `quiet_pullback`、高位缩量伸展否决（`S5 >= +1.25 & Vol Z20 < +0.8`）、`Qlib158` 5 日量能扩张失衡 `VSUMD5`
   - **当日开盘跳空 `gap_z` 与防追高否决**：`SPY > +1.5%`、`QQQ > +2.0%`、A 股 `> +1.0%` 高开否决
   - **Kronos 分层二值球面离散量化词元 `BSQ`**：美股 26 维 5 日标准化量价轨迹（64 类词元）；A 股 16 标的跨市场联合预训练 22 维形态词元（128 类词元 + 经验贝叶斯收缩微调）
5. **跨资产相关性边密度迟滞状态机（`V6.2` 新增）**：
   - 美股 8 资产篮子与 A 股 8 资产篮子的 20 日滚动相关性连边占比 `edge_density`（`|ρ| >= 0.50`）与施密特双阈值迟滞共振态 **`FUSED`（`>= 0.65` 进入、`<= 0.45` 退出）**
6. **宏观事件与机构调仓日历（`data/events.json`）**：
   - `CPI` 前 3 天窗口（`cpi_win`）、`NFP` 非农前 3–7 天窗口（`nfp_win`）、`FOMC` 议息决议规避与倒计时（`fomc_eve`, `to_fomc`）、**月底月初机构调仓回流窗口 `tom_flag`**（每月 27 日至次月 4 日）

### 3. 硬编码仓位风控墙与「仅展示不入模」隔离层

- **确定性风控墙（`risk_wall.py`，零 AI 调用，只管仓位与止损、不改买卖方向）**：仓位取 `min(15%/16% 波动率目标, 1/4 凯利定仓, 2×ATR20 单笔 1% 账户止损上限)`；全链路对齐强制执行 **14 自然日保鲜上限**（辅助打分项单点断更按剩余 `>=4/5` 有效权重重归一化，主干或否决闸门缺失直接 `Fail-Closed`）；触发 `FUSED` 跨资产共振时限仓 `<= 45%`，风控传感器盲态/过期（如 `High/Low`、`^SKEW` 或跨资产篮子缺失）时限仓 `<= 35%`（主标的过期冻结至 `0%`），触发单日巨震 `>= 2.5×ATR20` 或 `^SKEW >= 145` 时限仓 `<= 30%`，触发 `DRIFT` 回撤超限或 4 级夏普衰减 `CRITICAL` 时限仓 `<= 20%`。
- **仅作看板/群聊参考（严格 0 参与模型打分）**：美股盘前/盘后实时涨跌幅（`GET /api/extended-hours`）、`DeepSeek × Qwen` 四大家族被迫交易新闻归因与噪音过滤（`inefficiency.py`，实测筛除 `87.5%` 无关新闻）、Polymarket 宏观赔率、`/vxn` 历史相似波动区间。

---

## Eliminated Factors & Rejected Strategies (已淘汰方案与防踩坑红线)

以下所有方案均已在严格盘前零泄漏框架下实测证伪并永久淘汰（完整进化树、Git 全史里程碑与 30 项实验记录见 [`docs/model_releases.md`](docs/model_releases.md) 与 [`artifacts/ml_champion/trials.csv`](artifacts/ml_champion/trials.csv)，由只读核查器 `scripts/verify_trials.py` 强制审计，**后续迭代严禁重复引入**）：

| 类别 | 已淘汰因子 / 策略方案 | 2015–2026 零泄漏实测结果与淘汰原因 |
|---|---|---|
| **新闻猜涨跌与情绪列** | ① LLM 看新闻标题猜涨跌/否决买点（`surprise-v1`, `#05/#18`）<br>② 模型内保留 `FinBERT` 情绪列 `fin_neg_z60 / fin_sent_z60` 及线上 17 词词典回退拼接（`#19/#23`） | ① 被旧版新闻标签拦截的 `V6` 买点中 **`67.7%–75.0%` 原本全是赚钱交易**（恐慌底部媒体必然喊空，且存在比特币跌价误杀美股等杂讯）；<br>② 历史 `FinBERT`（均值 `0.444`）与线上词典（均值 `0.208`）拼接造成 **`-0.972` 实时假乐观偏移 Bug**。现已在 `V3/V4/V6.2` 推理中 **100% 物理拔除新闻表查询**（CI 永久断言禁止入模）。 |
| **美股盘前/盘后价格入模** | 将当日盘后混入同日回测（`#07` 未来函数拦截），或将严格零泄漏的 `D-1` 盘后 + `D` 盘前涨跌幅加入美股买点打分（`#08`） | `D-1` 盘后与 `D` 盘前涨跌同 `Open[D]` 开盘跳空相关性高达 `0.50` 与 `0.999`（早已被开盘入场价充分计价），与开盘后 5 日收益相关性仅 `~0.00–0.05`；强行入模使美股胜率从 `71.4%` 暴跌至 **`52.4%–59.5%`**。仅保留看板展示，严禁入模。 |
| **全样本黑盒与单标的堆复杂度** | ① 全交易日直接训 GPU Transformer + TCN-BiGRU + GBDT（`V1`, `#01`）<br>② 不加内部风格数据、在原上证 OHLCV 上强训深度 GRU + GPU XGBoost（`#09`） | ① 日常无事件交易日信噪比极低，全样本黑盒 `top10%` 胜率仅 **`60.2%–62.8%`**（跑输 `68%` 规则基线）；<br>② 单上证 4,480 行强堆深度模型样本外跌至 **`62.4%–67.3%`**。确立“只在极值候选区做双阶段元过滤”铁律。 |
| **跨周期变号或停披的跨市场数据** | ① 东财北向资金日度净买入、恒生指数 `^HSI`、铜期货 `HG=F`、券商 ETF `512880.SS`（`#10`）<br>② 美债收益率曲线绝对斜率 `curve_z252`（`#06`）<br>③ A 股两融日买入周转率 `rz_turn_z`（`#26`） | ① 北向日度成交自 `2024-08` 停披断流，其余三项在 `2015` 前后相关性正负反转（`71.2%–72.4%`）；<br>② `2022–2024` 美债长期倒挂造成非平稳水平漂移；<br>③ 两融周转率噪音稀释上证胜率至 `73.8%–74.4%`（仅保留纯余额去杠杆 `rz_chg5_z / rz_chg20_z`）。 |
| **外部预训练权重与共线宽表拼接** | ① 直接搬用 HuggingFace 开源 `Kronos-small/base` 预训练权重（`#13`）<br>② 把 `BSQ` 词元概率（`#14`）或 `Qlib158 / GTJA191 / Academic` 13 个连续量价指标直接塞进 `X_meta`（`#27`） | ① 外部权重训练数据截止 `2025-06`，测 `2015–2025` 属严重未来数据穿越；<br>② 在每折 `~200–350` 条候选样本上与既有 26D/22D `BSQ` 及 VWAP 特征高度共线，直接拓宽 `X_meta` 使 `SPY` 跌至 **`69.5%–72.6%`**、上证跌至 **`74.3%–75.0%`**。 |
| **不当门控与跨市场生搬硬套** | ① 硬性跳过 `SPY` 5 日内连续第 2–4 天重叠信号（`#24`）<br>② 把 `SPY` 首日做空拥挤门控生搬到 `QQQ`（`#25`）或放宽 `QQQ` 超卖救援至 `rsi2 <= -0.45`（`#15`） | ① 拆解证实 `SPY` 连跌首日孤立胜率仅 `70.07%`，而第 2–3 天洗盘触发胜率高达 **`75.14%`**，硬跳次日使胜率跌至 `70.1%–71.7%`；<br>② `QQQ` 科技股首日深 V 弹性强，强套首日拥挤门控反降 `-0.38pp`，放宽 `rsi2` 则混入趋势下跌噪音跌至 `68.1%–69.6%`。 |

## Storage & Architecture

`data/forecast.db` and Supabase PostgreSQL (`deploy/schema.pg.sql`) share **6 orthogonal tables** without foreign keys or redundant OHLCV copies (`src/forecast_log/db.py`):

| Table | Primary Key | Role |
|---|---|---|
| `bars` | `(symbol, date)` | Daily `open, high, low, close, volume`, settlement flag `is_closed` (`16:15 ET` / `15:05 CST`), and `fetched_at` across 35 symbols (`213k+` rows, including `CN_RZRQ.EM` margin balance). |
| `signals` | `(market, date)` | Pre-open `entry`, 3d/5d outcomes, composite scores, and 53-bit-safe `factors_packed` masks for `spy`, `qqq`, `ssec`, and `ndx` (`LEFT JOIN bars` on read). |
| `news` | `(as_of, doc_id)` | Time-gated historical Wikipedia `Portal:Current events` corpus (`129k+` items) and daily WSJ / CNBC / Fed / SEC / Yahoo RSS fetches. |
| `news_labels` | `(as_of, model, prompt_version)` | Structured `JSONB` / `TEXT` daily news regime, severity, and surprise labels (`6k+` rows across `deepseek-chat`, `deepseek-flash`, `qwen3.8-flash`). |
| `agent_eval` | `(dataset, question_id, predictor)` | Per-question benchmark probabilities, Brier inputs, USD cost, latency, tool calls, and gate violations. |
| `chat_messages` | `(thread_id, seq)` | Persistent market context snapshots, user prompts, and multi-round `DeepSeek × Qwen` stance transcripts. |

- **Pure-NumPy Dual-Mode Inference (`highfreq.py`, `champion.py`, `sniper.py`, `risk_wall.py`, `GET /api/champion`)**: Evaluates `V6.2` zero-news forced-flow & cross-asset `FUSED` regime meta-ensembles (`highfreq_v6.npz`), `V4` ultra-low-frequency Sniper ensembles (`sniper_v4.npz`), `V3` bagged causal FiLM Transformers (`champion_v3.npz`), and deterministic Quarter-Kelly Risk Wall sizing directly from `.npz` bundles (`src/forecast_log/models/`) for zero-dependency live `next_open` scoring and leak-free `2015+` walk-forward replay.
- **On-Demand Intraday Refresh (`server.py`, `yahoo.py`)**: `POST /api/refresh` re-fetches overdue unclosed bars (`is_closed = 0` past local market close) immediately and throttles active intraday refreshes to a 5-minute cooldown.
- **Immutable Locks & Daily News (`commands.py`, `daily.py`)**: `forecast-log lock` writes append-only ex-ante probabilities (`forecasts/<id>.json`) settled later by `resolve` and `score`; `daily` classifies post-close RSS/GDELT headlines without overriding price rules.

## CLI & Companion Docs

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env    # Configure DEEPSEEK_API_KEY and optional QWEN_API_KEY
```

| Command | Description |
|---|---|
| `forecast-log serve [port]` | Start the local HTTP server (default `8731`) |
| `forecast-log fetch` / `cross` / `backtest` | Fetch incremental OHLCV, recompute cross-asset signals, or run walk-forward `VXN` backtests |
| `forecast-log lock` / `resolve` / `score` | Lock ex-ante probabilities for `questions.json`, settle outcomes after close, and compute Brier scores |
| `forecast-log daily` / `news-backfill` | Ingest time-gated daily RSS/GDELT headlines with LLM tone read, or backfill Wikipedia historical news |
| `forecast-log news-ab` / `news-veto` | Run DeepSeek vs. Qwen news labeling A/B tests and bearish-veto backtests |
| `forecast-log agent-forecast` / `agent-eval` | Produce pooled shadow forecasts or run shared-intersection historical benchmarks (`agent-report` to format) |
| `forecast-log sim` / `sim-backtest` | Run single policy shock scenarios (`rule` / `homogeneous` / `llm`) or multi-event historical shock backtests |
| `python scripts/ml_champion_cli.py` | Print `2015–2026` out-of-sample `V6.2` + `V4` ensemble benchmarks and live pre-open signals across `SPY`, `QQQ`, and `000001.SS` |
| `python scripts/verify_trials.py` | Run the read-only multiple-testing `t-stat` (`20 bps` cost), breakeven-fee, 1,000-run permutation/Bootstrap, and Bull/Bear/Structural regime verifier over `artifacts/ml_champion/trials.csv` |

Detailed notes: [`docs/model_releases.md`](docs/model_releases.md) (model release history & V6 roadmap) · [`SUBMISSION.md`](SUBMISSION.md) (executive benchmark brief) · [`docs/agent.md`](docs/agent.md) (agent & anti-leakage design) · [`docs/sim.md`](docs/sim.md) (policy simulator math & backtests) · [`docs/news_ab.md`](docs/news_ab.md) (multi-model news A/B) · [`arch.md`](arch.md) (Supabase + Cloudflare Worker architecture & factor rules) · [`deploy/README.md`](deploy/README.md) (Cloudflare Workers + D1).
