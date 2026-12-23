# TODO：统一超短线 `1~3d / 1~5d` 回测口径与个股「四大板块定价族」分模训练（2026-12）

> **最终定稿口径（2026-12-22 确认，指数与 17 只个股 100% 统一）**：
> - **买入价（入场基准）**：信号日当天开盘价 **`Open[T]`**（盘前 / `< T` 出信号，集合竞价按开盘价成交；清理 `base_close` 旧注释歧义）。
> - **命中判定（主口径）**：以**未来收盘价**为准，只看超短线窗口内是否出现上涨（买点）或下跌（卖点）：
>   - **`1~3d` 命中**：`max(Close[T..T+2]) > Open[T]`（卖点为 `min(Close[T..T+2]) < Open[T]`）
>   - **`1~5d` 命中**：`max(Close[T..T+4]) > Open[T]`（卖点为 `min(Close[T..T+4]) < Open[T]`）
> - **防失真护栏**：保留该口径作为第一主指标，同时**固定并排展示「无脑天天买 1~3d / 1~5d 基准」与「超额 Lift（信号命中率 - 基准命中率）」**，避免 75%–83% 的高基准掩盖模型真实区分度。

---

## 一、待对齐的现状差异与三大问题

### 1. 指数与个股现行口径不一致
- **指数端（`/spy`、`/qqq`、`/a-shares`：`cross.py`、`china.py`、`web/points.html`）**：目前只检查 `d3`（`Close[T+2]`）和 `d5`（`Close[T+4]`）两个固定收盘日，跳过 `T`、`T+1`、`T+3`。需统一补齐并切换到 `hit_1_3` / `hit_1_5` / `sell_hit_1_3` / `sell_hit_1_5`。
- **个股端（17 只个股：`stock_signals.py`、`web/points.html`、`web/ctxbar.js`）**：已是 `1~3d / 1~5d` 任一日收盘高于 `Open[T]`，但缺少同步展示无脑基准对比及跨端统一命名。

### 2. 「1~5 天命中率 80%+」高基准与微观成交偏置
1. **高基准错觉（必须看超额 Lift）**：
   - 在 `1~5d` 任一天收盘高于 `Open[T]` 口径下，随机闭眼天天买（无脑基准）本身就高达：**指数 `81.2%–83.3%`**（`SPY 83.3%` / `QQQ 82.3%` / `SSEC 81.2%`），**样本个股 `74.7%–78.5%`**。
   - 因此评估信号质量**不能只看绝对命中率**，必须看 **`信号命中率 - 无脑基准 = 超额 Lift`**。
2. **`Open[T]` 集合竞价「既看又买」的微观成交偏置**：
   - 现行 `stock_signals.py` 在 `prior_score[i]` 中使用了当日开盘跳空 `gap_z[i] = log(Open[T] / Close[T-1]) / sigma` 进行打分扣减与高开否决，同时又假设按 `Open[T]` 原价成交。实盘中盘前决策不能偷看 `Open[T]`。
3. **跨板块共用一套权重导致因子正负抵消**：
   - 2022–2026 样本外 IC 实测表明：`红利 5d 跑赢半导体` 对长江电力是强正向因子（`IC = +0.1248`），对 AI 科技（`-0.0278`）和顺周期（`-0.0664`）则是负向；`半导体 20d 走弱` 对长电为正（`+0.0756`），对 12 只 AI 半导体/PCB 股为强负（`-0.1110`）；`原油 USO 20d 走强` 对长电为负（`-0.0784`），对招商轮船/中国巨石为正（`+0.0835`）。

---

## 二、待办开发清单（Actionable TODO Checklist）

### Phase 1：全站统一 `Open[T]` 入场 + `1~3d / 1~5d` 收盘命中口径
- [x] **1.1 指数端对齐 `1~3d / 1~5d`（`/spy`、`/qqq`、`/a-shares`）**：
  - [x] 在 `cross.py` / `china.py`（及对应导出层 `artifacts_db.py`、`deploy/worker.mjs`）统一计算并输出 `hit_1_3`、`hit_1_5`、`sell_hit_1_3`、`sell_hit_1_5`（全部以 `Open[T]` 为基准、`Close[T..T+2]` 与 `Close[T..T+4]` 为判定依据），并将旧 `base_close` 注释更正为 `Open[T]` 入场价。
  - [x] 同步更新 `web/points.html` 与 `web/ctxbar.js`：指数与个股走同一套渲染逻辑，主展示统一为 **`1~3d` 命中率** 与 **`1~5d` 命中率**（不再把 `d3/d5` 定点收盘作为主口径）。
- [x] **1.2 彻底解耦盘前决策与 `Open[T]` 成交价（消除 9:25 竞价偷看偏置）**：
  - [x] 模型打分 `prior_score` 与信号生成**严格只允许使用 `<= T-1` 已收盘特征与隔夜 `< T` 美股收盘特征**（确保实盘可在集合竞价直接挂单吃到 `Open[T]`）。
  - [x] 若启用开盘高开熔断门控，仅保留于可选规则开关（`stock_gap_veto`），从 ML 主打分与高频/低频信号生成中彻底剥离，零未来偷看。
- [x] **1.3 并排展示「无脑基准」与「超额 Lift」**：
  - [x] 看板统计栏在 `1~3d` / `1~5d` 命中率旁固定并列显示 **`无脑天天买基准`** 与 **`较基准超额 (Lift)`**（附 `N_eff = N / 5` 显著性评估）。
  - [x] 明确标注窗口包含信号日收盘 `Close[T]`（便于理解当天收阳即命中的口径含义）。
- [x] **1.4 Purged & Embargoed Walk-Forward 样本隔离**：
  - [x] 5 日重叠标签训练/校准时强制保留 `5` 个交易日隔离带（`k <= i - 5` 及按年 `target_date < YYYY-01-01` 分折权重），按非重叠等效样本数 `N_eff = N / 5` 计算统计显著性（t-stat / p-value），低于显著性阈值的股票直接标灰提示「样本不足或无显著超额」。

### Phase 2：按「六大独立板块定价原型（Sector Archetypes）」池化分模训练（替代单股独立拟合与跨板块混训）
> **原则**：**严禁不同板块混训串味（如港股 MiniMax 独立于 A 股科技、油运独立于玻纤），也禁止单股小样本过拟合**；按经济定价机制拆分为 **6 个独立板块原型**（目标股 + 同板块同业联合池化训练，按年 Purged Walk-Forward 分折导出）。

- [x] **2.1 原型 A：`tech_high_beta`（A 股 AI 算力 / 存储 / 半导体封测设备 / 高速 PCB，12 只目标股 + 15 只同业池化 `39,811` 样本）**
  - 覆盖标的：`haiguang`、`shuguang`、`xiangnong`、`baiwei`、`zhaoyi`、`changxin`、`tongfu`、`changdian`、`jingce`、`hudian`、`shenghong`、`dongshan`。
  - Colab Tesla T4 GPU `hybrid_50_50` 2022–2026 Purged OOS：`1~3d 75.1% (+5.96pp)`，`1~5d 81.7% vs 75.7% (+6.04pp, t=2.67)`，卖点 `1~5d 78.6% (+2.84pp)`。
- [x] **2.2 原型 B：`hk_ai_tech`（港股 AI 大模型与港科独立族：`minimax` `0100.HK` + `2513.HK` 智谱 + `3033.HK` 恒科 + `3086.HK` + `FXI`，`3,535` 样本）**
  - 纯港美特征零 A 股串味，含 `2026`（`< 2026-01-01`）与 `2026H2`（`< 2026-07-01`）双隔离折 + `live` 折。
  - Colab GPU `hybrid_50_50` Purged OOS：`1~5d 72.7% vs 66.7% (+6.06pp)`（较混训 A 股科技提升 **`+10.5pp`**）。
- [x] **2.3 原型 C：`dividend_bond_proxy`（红利久期防御锚：长江电力 `changjiang` + 华能/国投水电池化 `4,920` 样本）**
  - Colab GPU `hybrid_50_50` Purged OOS：`1~3d 74.8% (+4.56pp)`，`1~5d 79.8% (+2.27pp)`（叠加科技抽血门控实盘盲测 `81.5%, +4.0pp`），卖点 `1~5d 78.6% (+3.88pp)`。
- [x] **2.4 原型 D：`shipping_tanker_dividend`（远洋油运与航运周期独立族：招商轮船 `zhaoshang` + 中远海能/招商南油/中远海控池化 `6,560` 样本）**
  - Colab GPU 自动优选防过拟合 `ridge_only`：买点 `1~3d 69.8% (+0.67pp)`、卖点 `1~5d 77.7% (+2.14pp)`；买点 `1~5d 75.5% (-1.84pp)` 在界面按 `N_eff` 诚实标灰提示无显著超额。
- [x] **2.5 原型 E：`fiberglass_new_materials`（玻纤新材料与 AI 电子布独立族：中国巨石 `jushi` + 中材科技/国际复材池化 `3,954` 样本）**
  - Colab GPU `hybrid_30_70` Purged OOS：`1~3d 74.8% (+6.76pp)`，`1~5d 81.3% vs 74.8% (+6.48pp)`，卖点 `1~5d 76.3% (+0.79pp)`。
- [x] **2.6 原型 F：`cash_defensive_medical`（高现金储备医疗出海：九安医疗 `jiuan` + 鱼跃/迈瑞医疗池化 `4,920` 样本）**
  - Colab GPU `mlp_lcb_only` Purged OOS：`1~3d 71.5% (+5.38pp)`，`1~5d 82.3% vs 73.8% (+8.47pp)`，卖点 `1~5d 88.8% (+9.70pp)`。

### Phase 3：工程落地与双端一致性锁死
- [x] **3.1** 新建离线训练与板块交叉验证脚本 `scripts/train_sector_archetypes.py`（仅读 `data/forecast.db` `bars` 表，输出按年 Purged Walk-Forward 分折权重 `src/forecast_log/models/sector_archetypes.json` 与审计报告 `artifacts/ml_champion/sector_archetypes_report.json`，零额外数据库表）。
- [x] **3.2** 同步升级 `src/forecast_log/stock_signals.py` 与 `deploy/stock_signals.mjs`（含 `deploy/sector_archetypes_weights.mjs`），17 只个股 Python 与 Cloudflare Worker 双端 **0 差异**字节级一致。
- [x] **3.3** 更新 `web/points.html` 与 `web/ctxbar.js` 右侧统计面板与顶栏：指数与个股统一展示**「`1~3d / 1~5d` 命中率 vs 无脑天天买基准（超额 Lift）」**与等效样本显著性标识（买点看未来收盘高于 `Open[T]`，卖点看低于 `Open[T]`）。

---

## 附录（历史留档）：指数 V5 → V6.2 高频/低频双模升级记录（已完成 ✓）

> 指数看板（`/spy`、`/qqq`、`/a-shares`）V5 → V6.2 升级已完成，详见 `README.md` 与 `docs/model_releases.md`。
- **SPY 现役高频 V6.2 (`highfreq_v6.npz`)**：`2015–2026` 看涨 307 笔，定点 5d 胜率 `73.29%`，5d 单笔均收益 `+0.853%`。
- **QQQ 现役高频 V6.2 (`highfreq_v6.npz`)**：`2015–2026` 看涨 280 笔，定点 5d 胜率 `72.50%`，5d 单笔均收益 `+1.477%`。
- **A 股上证现役高频 V6.2 (`highfreq_v6.npz`)**：`2015–2026` 看涨 172 笔，定点 5d 胜率 `75.58%`，5d 单笔均收益 `+1.096%`。
