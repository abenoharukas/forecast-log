# forecast-log

Point-in-time market forecasting, cross-asset signal validation, gated LLM agent evaluation, and multi-agent policy simulation—built with strict anti-leakage cutoffs (`as_of`) so every probability and signal is scored against out-of-sample reality.

## Quick Start

```bash
make            # Creates .venv, downloads data/forecast.db, starts http://127.0.0.1:8731/
```

`data/forecast.db` is published as an overwritten release asset on [`data-latest`](https://github.com/abenoharukas/forecast-log/releases/tag/data-latest) (never committed to git history) and ships pre-populated with 34 market series, 4 signal markets (`spy`, `qqq`, `ssec`, `ndx`), pure-NumPy dual-mode AI ensemble weights (`src/forecast_log/models/*.npz`), historical news + multi-model LLM labels, and evaluation runs.

| Command | Description |
|---|---|
| `make` / `make dev` | Start local dashboard server on port `8731` (`make dev PORT=9000` to override) |
| `make refresh` | Incrementally fetch latest Yahoo Finance / Tonghuashun Fuyao bars across all 34 symbols and recompute local signals |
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

- **Method**: Pairs a **High-Frequency Mode** (`高频模式`: V6.1 100% zero-news forced-flow & Kronos-inspired meta-ensemble combining hierarchical binary spherical candlestick quantization `BSQ`, VWAP/turnover center-of-gravity microstructure, strictly `T-2` aligned A-share margin forced-deleveraging `CN_RZRQ.EM`, US isolated Day-1 short-crowding confirmation, A-share dividend-vs-growth style/breadth gating, stationary domain priors, L2 logistic, histogram GBDT, 5-path bagged multi-task SiLU MLPs, and multi-path uncertainty LCB) and an **Ultra-Low-Frequency Sniper Mode** (`低频模式`: V4 `3.2x` false-positive-penalized precision ensemble targeting extreme oversold/rescue setups) with 9 orthogonal pre-open switches (`^TNX`, `DX-Y.NYB`, `HYG/TLT`, `^VIX` composite, `CPI`/`NFP` windows, `^TNX`/`USO`/`^SKEW`/open-gap vetoes, role-split $S_5 \times \text{Vol Z20}$, National Team ETF `Z20`, and inverse-ETF short-volume `Z20`), deterministic Quarter-Kelly Volatility-Targeted Risk Wall (`risk_wall.py`), and 4-family forced-flow news attribution (`inefficiency.py`, strictly isolated from model scores), running 100% in pure NumPy at zero PyTorch/GBDT runtime cost.
- **Controls**: Toggle **High-Frequency (`高频模式`)** vs. **Low-Frequency (`低频模式`)** (`?mode=low`) or customize the **9 US / 9 A-share switches** in `factors ▾` (`ctxbar.js`), switch `SPY` / `QQQ` / `000001.SS`, inspect point-in-time AI probabilities (`P(5d↑)`, `P(TP)`), cross-asset metrics, Polymarket odds, and `DeepSeek × Qwen` forced-flow mechanism audits on any arrow (`#signal-popover`), or debate `BUY` / `SELL` / `HOLD` in the AI group chat (`group_chat.py`).
- **Benchmark**: Under strict `2015–2026` purged walk-forward validation, **High-Frequency Mode V6.1** (`highfreq_v6.npz`) reaches `73.3%` 5-day `BUY` precision on `SPY` (`307` calls, `81.8%` d3/d5, `+0.85%` avg 5d), `72.0%` on `QQQ` (`286` calls, `82.2%` d3/d5, `+1.45%` avg 5d), and `75.1%` on `000001.SS` (`173` calls, `83.8%` d3/d5, `+1.09%` avg 5d)—with `72.0%–74.5%` combined `BUY+SELL` precision—while **Low-Frequency Mode V4** (`sniper_v4.npz`) reaches `81.6%` on `SPY` (`38` calls, `92.1%` d3/d5), `81.5%` on `QQQ` (`27` calls, `96.3%` +1.2%/close TP), and `71.4%` on `000001.SS` (`35` calls, `82.9%` d3/d5).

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

## Storage & Architecture

`data/forecast.db` and Supabase PostgreSQL (`deploy/schema.pg.sql`) share **6 orthogonal tables** without foreign keys or redundant OHLCV copies (`src/forecast_log/db.py`):

| Table | Primary Key | Role |
|---|---|---|
| `bars` | `(symbol, date)` | Daily `open, high, low, close, volume`, settlement flag `is_closed` (`16:15 ET` / `15:05 CST`), and `fetched_at` across 34 symbols (`209k+` rows). |
| `signals` | `(market, date)` | Pre-open `entry`, 3d/5d outcomes, composite scores, and 53-bit-safe `factors_packed` masks for `spy`, `qqq`, `ssec`, and `ndx` (`LEFT JOIN bars` on read). |
| `news` | `(as_of, doc_id)` | Time-gated historical Wikipedia `Portal:Current events` corpus (`129k+` items) and daily WSJ / CNBC / Fed / SEC / Yahoo RSS fetches. |
| `news_labels` | `(as_of, model, prompt_version)` | Structured `JSONB` / `TEXT` daily news regime, severity, and surprise labels (`6k+` rows across `deepseek-chat`, `deepseek-flash`, `qwen3.8-flash`). |
| `agent_eval` | `(dataset, question_id, predictor)` | Per-question benchmark probabilities, Brier inputs, USD cost, latency, tool calls, and gate violations. |
| `chat_messages` | `(thread_id, seq)` | Persistent market context snapshots, user prompts, and multi-round `DeepSeek × Qwen` stance transcripts. |

- **Pure-NumPy Dual-Mode Inference (`highfreq.py`, `champion.py`, `sniper.py`, `GET /api/champion`)**: Evaluates V5 two-stage meta-ensembles, bagged causal FiLM Transformers, GBDT trees, and domain priors directly from `.npz` bundles (`src/forecast_log/models/`) for zero-dependency live `next_open` scoring and leak-free `2015+` walk-forward replay.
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
| `python scripts/ml_champion_cli.py` | Print `2015–2026` out-of-sample AI ensemble benchmarks and live pre-open signals across `SPY`, `QQQ`, and `000001.SS` |

Detailed notes: [`docs/model_releases.md`](docs/model_releases.md) (model release history & V6 roadmap) · [`SUBMISSION.md`](SUBMISSION.md) (executive benchmark brief) · [`docs/agent.md`](docs/agent.md) (agent & anti-leakage design) · [`docs/sim.md`](docs/sim.md) (policy simulator math & backtests) · [`docs/news_ab.md`](docs/news_ab.md) (multi-model news A/B) · [`arch.md`](arch.md) (Supabase + Cloudflare Worker architecture & factor rules) · [`deploy/README.md`](deploy/README.md) (Cloudflare Workers + D1).
