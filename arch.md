# 架构与用法（Supabase PostgreSQL + Cloudflare Worker）

线上 `forecast.lumixraku.org` 的数据库和本地 `data/forecast.db` **同一套结构、同一份内容**。

## 数据模型

全库保留 6 张正交业务表（无外键约束），定义在 `src/forecast_log/db.py::ensure_schema`，线上建表 SQL 分别为
`deploy/schema.pg.sql`（Supabase PostgreSQL）与 `deploy/schema.sql`（Cloudflare D1 备用）：

| 表 | 内容 |
|---|---|
| `bars` | 全品种日线 OHLCV、`is_closed`、`fetched_at` |
| `signals` | 信号市场（`spy`、`qqq`、`ssec` 及策略基准 `ndx`）的信号列 + `factors_packed` 位图 |
| `news` | 每日新闻标题、正文与抓取来源（按单篇新闻粒度，`PRIMARY KEY (as_of, doc_id)`） |
| `news_labels` | 多模型每日新闻结构化打标结果（按日期×模型×Prompt 文档粒度，JSON/JSONB 列 `label` 与 `meta`） |
| `agent_eval` | LLM 盲测结果扁平表（一题 × 一个预测模型一行） |
| `chat_messages` | DeepSeek × Qwen 群聊历史 |

旧版的 `market` / `session` / `market_node` / `contexts` / `factor_key` /
`timeline_*` / `agent_dataset` / `agent_node` 已全部废弃。

### 读路径

| 接口 | 数据来源 |
|---|---|
| `/api/cross/{spy,qqq,ssec,ndx}` | `signals LEFT JOIN bars`，汇总/分档/对比在 Worker 里算 |
| `/api/signal-detail` | `signals` + `bars` + `news` + `news_labels` 逐日溯源快照（含反向 ETF 做空比、`Z20`、`^SKEW` 与 Polymarket） |
| `/api/news`、`/api/news/refresh` | `news` + `news_labels` + `bars` 跨资产与 T-1 反向 ETF 做空占比参考面板 |
| `/api/agent/{deepseek,qwen}` | `agent_eval`，Brier / LogLoss / ECE 在 Worker 里算 |
| `/api/timeline` | `_meta/timeline.json` 静态资源（VXN 类比模型是 ~900 行 numpy，部署时算好） |
| `/api/state` | 六张表的水位线，给增量同步用 |
| `/api/chat/threads`、`/api/chat/messages` | `chat_messages` |
| `/api/refresh` | 增量补抓 Yahoo `bars` 并重算更新 4 个市场的 `signals` |
| `/api/ingest` | 仅接受对六张表的 `INSERT [OR REPLACE\|IGNORE]`，单条 SQL ≤ 95 KB |

`_meta/cross-*.json` 只放静态定义（问题文案、开关列表、日历/新闻来源说明），每天的数值来自数据库。

## 信号开关与全量因子体检结论（9 美股 / 9 A 股）

所有跨资产、势能伸展度 $S_5 = \frac{\ln(C_{T-1}/C_{T-6})}{\sqrt{5}\cdot\sigma_{20}}$、量能冲量 `Vol Z20`、国家队宽基占比、反向 ETF 与期权偏度因子均严格按 **开盘前 `T-1` 已收盘口径**（`bar.date < T AND is_closed = 1`，入场与基准价均为 `T` 日 `Open`，结算对比 `T+2` 与 `T+4` 日 `Close`）计算，本地 `src/forecast_log/cross.py`、`china.py`、`artifacts_db.py` 与边缘 `deploy/signals.mjs` 完全逐位对齐（混合位宽 `factors_packed`：前 8 槽各 4 bit 支持多档共振，第 8 槽起各 2 bit，总宽 ≤ 36 bit 远低于 JS 53-bit 安全整数上限）。

### 1. 美股保留的 9 个正交开关（`spy` · `qqq`，`ndx` 为前 7 个）

| 槽位 | Key | 类型 | 默认 | 规则与 2008–2026 实证依据 |
|---|---|---|---|---|
| 0 | `composite` | `trigger` | 必选 | 开盘前 5 因子（`^TNX` 20d/5d、`DX-Y.NYB` 20d、`HYG/TLT` 20d、`^VIX` 年中位偏离）扩张 Z 均值 `≥ 90%` 分位（QQQ 单笔 5d 均值 `+1.19%`） |
| 1 | `cal_cpi` | `trigger` | 开启 | CPI 公布前 `0–3` 天且复合分 `≥` 中位（2015+ 样本外胜率 `64.2%–65.1%`） |
| 2 | `cal_nfp` | `trigger` | 开启 | NFP 非农前 `3–7` 天且复合分 `≥` 中位（SPY 胜率 `67.8%` `p=0.005`） |
| 3 | `tnx_surge_veto` | `veto` | 必选 | `^TNX` 5 日急升 `≥ +15bp` 否决买入（被砍样本胜率仅 `35.7%`、SPY 均值 `-1.58%`） |
| 4 | `oil_surge_veto` | `veto` | 开启 | 原油 `USO` 20 日大涨 `≥ +12%` 否决买入（被砍样本胜率 `56.9%`、均值 `+0.15%`） |
| 5 | `skew_tail_veto` | `veto` | 开启 | `^SKEW ≥ 145` 尾部期权保护否决买入（被砍样本均值 `+0.24%` vs 保留 `+0.99%`） |
| 6 | `short_vol_resonance` | `sell_confirm` | 开启 | 杠杆加权反向 ETF 名义做空比 `(DV_SH+2×DV_SDS+DV_PSQ+2×DV_QID)/(DV_SPY+DV_QQQ)` 对数 20 日 `Z20 ≥ +1.0` 确认卖出（编码 `1`）；`Z20 ≥ +1.5` 编码 `2`，在买入侧作为逼空燃料保留不否决 |
| 7 | `spy_gap_veto` / `qqq_gap_veto` | `veto` | 开启 | 开盘防追高：`SPY` 高开 `> +1.5%`（被砍均值 `-0.37%`），`QQQ` 高开 `> +2.0%`（被砍均值 `-0.69%`） |
| 8 | `spy_stretch_vol_veto` / `qqq_stretch_vol_veto` | `veto` | 开启 | 高位虚涨耗竭否决：`T-1` 前 5 日无量纲势能 `S5 ≥ +1.25`（约 `2.8` 倍日波幅）且缺乏巨量冲量接力（`Vol Z20 < +0.8`）时否决追高（QQQ 样本外被砍 `34` 笔胜率仅 `38.2%`、均值 `-0.30%`，同时完整保留缩量慢牛与 `Vol Z20 ≥ +0.8` 巨量真突破 `83.3%`） |

### 2. A 股保留的 9 个正交开关（`ssec` / `000001.SS`，外加槽位 9 `sell_composite`）

| 槽位 | Key | 类型 | 默认 | 规则与 2008–2026 实证依据 |
|---|---|---|---|---|
| 0–2 | `composite` / `cal_cpi` / `cal_nfp` | `trigger` | 必选/开启 | 隔夜已收盘美股日 `D_us < T` 跨资产复合分 `≥ 90%` 分位，或 `CPI` 0–3d / `NFP` 3–7d 窗口且 `≥` 中位 |
| 3 | `huijin_etf_buy` | `trigger` | 开启 | 国家队四大宽基 ETF（`510300.SS` / `510050.SS` / `510500.SS` / `159919.SZ`）至少 3 只齐备且成交额占上证比对数 `Z20` 均值 `≥ +1.5` 触发护盘买点并豁免大盘量能门槛 |
| 4 | `ssec_vol_confirm` | `buy_confirm` | 开启 | 本土放量共振：`T-1` 上证归一化成交量对数 `Z20 ≥ +1.0` 确认美股买点（编码 `1`，`≥ +1.5` 编码 `2`），过滤缩量一日游；`huijin_etf_buy` 与 `ssec_oversold_exempt` 自动豁免 |
| 5 | `ssec_oversold_exempt` | `buy_exempt` | 开启 | 深跌负势能地量豁免：`T-1` 上证 5 日无量纲跌幅 `S5 ≤ -1.25`（编码 `1`，`≤ -1.75` 编码 `2`）时豁免 `ssec_vol_confirm` 放量要求，精准挽救缩量黄金坑（2015+ 挽救 `50` 笔胜率 **`70.0%`**） |
| 6 | `ssec_gap_veto` | `veto` | 开启 | A 股 `09:30` 高开 `> +1.0%` 否决追高（被砍样本 5 日均值 `-0.55%`） |
| 7 | `short_vol_resonance` | `sell_confirm` | 开启 | 隔夜美股反向 ETF 名义做空比 `Z20 ≥ +1.0` 确认 A 股卖出（OOS 1–3d 命中率 `75.7%`） |
| 8 | `cny_deprec_confirm` | `sell_confirm` | 关闭 | 可选汇率贬值共振：盘前 `CNY=X` 20 日上行（人民币贬值通道）确认卖出 |

### 3. 真实基准指标（2015–2026 样本外 / 2008–2026 全样本）

#### A. 纯 NumPy 高低频双模 AI 集成（2015–2026 严格盘前 Purged Walk-Forward）

- **高频模式 (`highfreq_v5.npz` · `src/forecast_log/highfreq.py`，前端默认)**：采用解耦双阶段元标注（平稳领域先验 + L2 逻辑回归 + 深度受限直方图 GBDT + 温和防飞刀多任务 SiLU MLP + 因果 Super-Stacking）：
  - **SPY**：`BUY` `289` 笔（`24.3/年`）5d 胜率 **`70.6%`**（`2020+` **`72.9%`**）、d3/d5 止盈率 **`79.6%`**、单笔 5d 均值 **`+0.80%`**；`SELL` `28` 笔 5d 胜率 **`71.4%`**；买卖总胜率 **`70.7%`**。
  - **QQQ**：`BUY` `287` 笔（`24.1/年`）5d 胜率 **`71.4%`**、d3/d5 止盈率 **`81.5%`**、单笔 5d 均值 **`+1.48%`**；`SELL` `17` 笔 5d 胜率 **`70.6%`**；买卖总胜率 **`71.4%`**。
  - **000001.SS**：`BUY` `176` 笔（`15.3/年`）5d 胜率 **`72.7%`**（`2020+` **`70.7%`**）、d3/d5 止盈率 **`79.6%`**、单笔 5d 均值 **`+1.10%`**；`SELL` `29` 笔 5d 胜率 **`69.0%`**；买卖总胜率 **`72.2%`**。
- **低频模式 (`sniper_v4.npz` · `src/forecast_log/sniper.py`，`?mode=low`)**：`3.2x` 假阳性重罚精选极端错杀共振买点，`SPY` `38` 笔 **`81.6%`**（d3/d5 **`92.1%`**）、`QQQ` `27` 笔 **`81.5%`**（+1.2%/收盘止盈 **`96.3%`**）、`000001.SS` `35` 笔 **`71.4%`**（d3/d5 **`82.9%`**）。

#### B. 9 开关纯规则基线（`factors ▾` 自定义面板）

- **SPY**：2015+ 样本外 `BUY` `368` 笔命中率 **`67.9%`**（基率 `59.6%`，提升 `+8.3 pp`，单笔均值 `+0.68%`；2015 前 `147` 笔 `68.7%`）；`SELL` `44` 笔命中率 **`65.9%`**（基率 `40.3%`，单笔均值 `+0.87%`）。
- **QQQ**：2015+ 样本外 `BUY` `370` 笔命中率 **`67.3%`**（基率 `59.2%`，提升 `+8.1 pp`，单笔均值 `+1.11%`；2015 前 `156` 笔 `65.4%`）；`SELL` `44` 笔命中率 **`63.6%`**（基率 `40.7%`，单笔均值 `+1.00%`）。
- **000001.SS**：全样本 `BUY` `336` 笔命中率 **`66.1%`**（基率 `53.6%`，`+12.5 pp`）；2015+ 样本外 `BUY` `280` 笔命中率 **`68.2%`**（基率 `54.7%`，提升 **`+13.5 pp`**，1–3d 命中率 `63.9%`）；2015+ `SELL` `37` 笔命中率 **`62.2%`**（基率 `45.3%`，`+16.9 pp`，1–3d 命中率 `75.7%`）。

### 4. 已验证淘汰的 10 个零增益 / 反作用开关（勿再回加至 `signals`）

经 2008–2026 全样本消融核验，以下开关已被永久移出信号位图（新闻与 LLM 标签仅保留在 `#news-view` 与 `#signal-popover` 供人工参阅）：
- `news_bullish`（SPY 胜率 `38.9%`，倒挂 `-19.9 pp`）、`rate_cut_boost`（QQQ `58.5%` 零超额 `p=0.99`）、`ssec_oversold_boost`（单笔 `+0.02%`）；
- `fomc_day`（被砍买点实际胜率 SPY `76.9%` / QQQ `69.2%`）、`rate_hike_veto`（被砍买点 SPY 胜率 `70.0%`）；
- `news_bearish` 与 `news_qwen*`（被砍买点胜率 `64.6%` 与保留完全一致）、`riskoff_hits`（QQQ `+0.04 pp`、A 股 `-0.49 pp`）、`commodity_surge_veto`（`GC=F` 净拉动 `< 0.2 pp`）；
- `*_below_ma20`（跌破 20 日均线一刀切误杀了 `89%` 的逼空深 V 买点，腰斩一半以上累计收益）。

## 用法

所有线上命令均以平台为前缀区分操作对象，并以 `deploy/sync`（增量）和 `reseed`（全量清空重灌）区分更新方式：

### 日常部署 / 数据更新（Supabase + Cloudflare Worker，当前线上）

```bash
# 1. 先把本地数据推进一步（拉 Yahoo 行情、重算信号写入 data/forecast.db）
make refresh

# 2. 打包页面与派生数据 + 增量同步 Supabase + 更新 Hyperdrive + 部署 CF Worker
make cf-supabase-deploy
```

需要全量清空重灌 Supabase 并部署 Worker：

```bash
make cf-supabase-reseed
```

只操作单边：

```bash
make supabase-sync        # 仅增量同步本地库 → 线上 Supabase（不动 CF Worker）
make supabase-reseed      # 仅清空并全量重灌线上 Supabase（不动 CF Worker）
make supabase-schema      # 仅在线上 Supabase 应用 deploy/schema.pg.sql
make cf-worker-deploy     # 仅打包静态页/派生数据并部署 CF Worker（不动数据库）
make cf-worker-dev        # 本地 workerd 调试 CF Worker（端口 8787）
make cf-build             # 仅本地生成 deploy/dist
```

### 旧版 Cloudflare D1（仅作回滚备用）

```bash
make cf-d1-deploy         # 打包 + 部署 CF Worker + 增量同步到线上 CF D1
make cf-d1-reseed         # 删库重建并全量导入线上 CF D1 + 部署 CF Worker
make cf-d1-seed           # 仅从 data/forecast.db 生成 deploy/seed/*.sql
make cf-d1-local-schema   # 仅在本地 wrangler dev 的 D1 建表
make cf-d1-local-sync     # 仅把本地库增量推送到本地 wrangler dev 的 D1
```

> D1 全量导入按 `deploy/seed/*.sql` 逐片执行，单文件约 3 MB。网络中断时脚本会停在当前
> 分片；已写入的分片可安全重跑（`INSERT OR REPLACE`）。恢复后可只重跑失败的分片，
> 再执行一次 `make cf-d1-deploy` 跳过种子继续部署。

### 增量同步范围

`scripts/sync_supabase.py` 与 `scripts/publish_d1.py` 按水位线增量上传：

- `bars`：每个品种最近 20 天的尾部（覆盖盘中修订和 `is_closed`）
- `signals`：最近 20 天 + 所有 `outcome IS NULL` 的行
- `news`：最近 3–5 天的 `as_of`（同一天可能补抓文档）
- `news_labels`：最近 14 天的 `as_of` / `generated_at`（多模型新增或重跑打标）
- `agent_eval`：`COUNT` 或 `generated_at` 变了才整份重发
- `chat_messages`：水位线之后的新消息

## 文件职责

| 文件 | 作用 |
|---|---|
| `deploy/schema.pg.sql` | Supabase PostgreSQL 建表 SQL（`news_labels` 使用 `JSONB`） |
| `deploy/schema.sql` | Cloudflare D1 建表 SQL（和 `db.py::ensure_schema` 对应） |
| `deploy/worker.mjs` | Worker：页面路由 + 六张表的读接口 + 增量写入 |
| `scripts/build_static.py` | 把 `web/` 复制到 `deploy/dist` |
| `scripts/build_d1_payloads.py` | 生成 `_meta/cross-*.json` 和 `_meta/timeline.json` |
| `scripts/export_d1_seed.py` | 本地库 → `deploy/seed/*.sql`（按 60 KB/语句、3 MB/文件切片） |
| `scripts/deploy_supabase.sh` | `make cf-supabase-deploy` / `make cf-supabase-reseed` 的完整流程 |
| `scripts/sync_supabase.py` | 本地库 → 线上 Supabase Postgres（`COPY` + `ON CONFLICT` 增量/全量同步） |
| `scripts/deploy_cf.sh` | 旧版 `make cf-d1-deploy` / `make cf-d1-reseed` 的完整流程 |
| `scripts/publish_d1.py` | 旧版 D1 增量推送六张表 |
| `deploy/dist/`、`deploy/seed/` | 生成物，已在 `.gitignore` |

## 验证

本地 `wrangler dev --local` 和线上都做过逐字段比对：

- `/api/cross/{spy,qqq,ssec,ndx}`、`/api/agent/{deepseek,qwen}`、`/api/timeline`
  与本地 `load_cross_market` / `load_agent_eval` / `load_timeline` 完全一致
- Worker 里按 Python 语义实现了 `round()`（half-even）和 `statistics.fmean`（精确求和），
  浮点末位不漂移
- 页面 `/`、`/spy`、`/qqq`、`/a-shares`、`/vxn`、`/agent`、`/sim` 均 200（`/ndx` 301 跳转至 `/spy`）

## 注意

- `/api/timeline` 和 cross 静态定义随**静态资源**发布，所以改完数据要 `make cf-supabase-deploy`（或至少 `make cf-worker-deploy`）；
  只跑 `make supabase-sync` 不会更新 timeline。
- `/api/chat/run`（真正的多模型群聊）仍只在本地 Python 服务里，线上 Worker 不跑 LLM。
- 若切回旧版 D1 且修改了 `wrangler.jsonc` 的 `database_id`，本地 `wrangler dev` 的 D1 是新库，
  需要重新 `make cf-d1-local-schema` + 导入种子。
- 更多部署细节见 `deploy/README.md`。
