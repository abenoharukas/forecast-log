# Cloudflare 部署（D1 + Worker + Static Assets）

线上数据库和本地 `data/forecast.db` **同一套结构、同一份内容**：

| 表 | 内容 | 本地行数（示例） |
|---|---|---|
| `bars` | 24 个品种客观日线 OHLCV（含反向 ETF 与 `^SKEW`） | ~164,500 |
| `signals` | 四个信号市场（`spy`、`qqq`、`ssec`、`ndx`）信号列 + `factors_packed` | ~18,400 |
| `news` | 每日新闻文档 | ~129,100 |
| `news_labels` | 多模型每日新闻结构化打标结果（`JSONB`/`TEXT`） | ~6,000 |
| `agent_eval` | LLM 盲测结果扁平表 | ~1,150 |
| `chat_messages` | DeepSeek × Qwen 群聊记录 | 少量 |

结构定义来自 `src/forecast_log/db.py::ensure_schema`，线上建表 SQL 分别为
`deploy/schema.pg.sql`（Supabase PostgreSQL）与 `deploy/schema.sql`（Cloudflare D1 备用）。

## 一条命令

```bash
# 当前线上：Cloudflare Worker + Supabase Postgres（Hyperdrive）
make cf-supabase-deploy   # 常规部署（增量同步 Supabase + 部署 CF Worker）
make cf-supabase-reseed   # 全量清空重灌 Supabase + 部署 CF Worker
make supabase-sync        # 仅增量同步 Supabase（不发 Worker）
make supabase-reseed      # 仅全量清空重灌 Supabase（不发 Worker）
make cf-worker-deploy     # 仅打包并部署 CF Worker（不动数据库）

# 旧版备用：Cloudflare Worker + Cloudflare D1
make cf-d1-deploy         # 常规部署：建库/建表、空库灌种子、部署 Worker、增量同步 D1
make cf-d1-reseed         # 删掉线上 D1，按本地 data/forecast.db 重新全量导入
```

`scripts/deploy_cf.sh` 的步骤：

1. 检查 `wrangler login`
2. `scripts/build_static.py` + `scripts/build_d1_payloads.py` 打包页面与派生数据
3. D1 建库/复用（`RESEED=1` 时先 `wrangler d1 delete`），把 `database_id` 写回 `wrangler.jsonc`
4. `wrangler d1 execute --file=deploy/schema.sql`
5. 空库时 `scripts/export_d1_seed.py` 生成 `deploy/seed/*.sql` 并逐片导入
6. `wrangler secret put INGEST_TOKEN`
7. `wrangler deploy`
8. `scripts/publish_d1.py` 做一次增量同步（刚灌过种子时基本空转）

`deploy/seed/` 是 70 MB 左右的生成物，已在 `.gitignore` 里；`make cf-d1-seed` 可单独重新生成。

## 数据怎么读

Worker 直接查上面六张表，不再有 `market` / `session` / `timeline_*` 这些旧表：

| 接口 | 数据来源 | 说明 |
|---|---|---|
| `/api/cross/{spy,qqq,ssec,ndx}` | `signals LEFT JOIN bars` | 逐日序列、8 美股 / 4 A 股开关位图解包、命中率汇总在 Worker 里算 |
| `/api/signal-detail` | `signals` + `bars` + `news` + `news_labels` | 箭头弹窗溯源（含反向 ETF 做空比、`Z20`、`^SKEW` 与新闻打标） |
| `/api/news`、`/api/news/refresh` | `news` + `news_labels` + `bars` | 实时新闻流 + T-1 做空成交占比与尾部期权参考 |
| `/api/agent/deepseek\|qwen` | `agent_eval` | Brier / LogLoss / ECE 在 Worker 里重算 |
| `/api/timeline` | `_meta/timeline.json` 静态资源 | VXN 类比模型是 ~900 行 numpy，部署时算好 |
| `/api/state` | 六张表 | 给增量同步用的水位线 |
| `/api/chat/threads\|messages` | `chat_messages` | 群聊历史 |

`_meta/` 下的 `cross-*.json` 只放**静态定义**（问题文案、8 美股 / 4 A 股精简开关列表、日历/新闻来源说明）；
每天的数值来自数据库。`_meta/timeline.json` 是唯一整份缓存的派生数据——数据变了执行 `make cf-supabase-deploy`。

`/api/chat/run`（真正的多模型群聊）仍只在本地 Python 服务里有，线上 Worker 不跑 LLM。

## 增量同步

`scripts/sync_supabase.py`（及备用 `scripts/publish_d1.py`）按水位线增量上传：

- `bars`：每个品种回传最近 20 天的尾部（覆盖盘中修订和 `is_closed`）
- `signals`：最近 20 天 + 所有 `outcome IS NULL` 的行
- `news`：最近 3–5 天的 `as_of`（同一天可能补抓文档）
- `news_labels`：最近 14 天的多模型结构化打标结果
- `agent_eval`：`COUNT` 或 `generated_at` 变了才整份重发
- `chat_messages`：水位线之后的新消息

写入走 `POST /api/ingest`，Worker 只接受对六张表的 `INSERT [OR REPLACE|IGNORE]`，
单条 SQL 上限 95 KB。token 泄漏也删不了库。

## `/api/refresh`

线上刷新会自动完成两件事：并发从 Yahoo 补抓全品种最新 `bars`（含盘中未收盘 K 线），随后在 Worker 侧通过 `deploy/signals.mjs` 直接重算 `ndx` / `spy` / `qqq` / `ssec` 的精简跨资产与做空共振因子及新交易日 `signals`（与本地 Python `cross.py` / `china.py` 口径逐位一致）并增量写回数据库；同时按市场时区做 5 分钟盘中冷却。

只有当静态派生资源（如 VXN `_meta/timeline.json` 或开关静态定义）变动时，才需要本地重新打包部署：

```bash
make refresh              # 本地拉行情并重算信号
make cf-supabase-deploy   # 重新打包派生数据 + 增量同步 Supabase + 部署 CF Worker
```

## 本地验证

`wrangler dev --local` + 本地数据库，逐接口和 Python 产物对比：

- `/api/cross/{spy,qqq,ssec,ndx}`、`/api/agent/{deepseek,qwen}`、`/api/timeline` 与本地
  `load_cross_market` / `load_agent_eval` / `load_timeline` **逐字段一致**（含浮点末位；
  `round()` 和 `statistics.fmean` 都在 Worker 里按 Python 语义实现）
- 页面 `/`、`/spy`、`/qqq`、`/a-shares`、`/vxn`、`/agent`、`/sim` 均返回 200（`/ndx` 301 跳转至 `/spy`）
- 群聊历史、`/api/state` 均从六张正交核心表直读

## 额度

全库约 100 MB，远低于 D1 单库上限。`news` 占大头（约 62 MB），写入主要发生在全量
seed；日常增量每天只有几十到几百行。
