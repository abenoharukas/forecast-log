# forecast-log

Point-in-time market forecasting, cross-asset signal validation, gated LLM agent evaluation, and multi-agent policy simulation—built with strict anti-leakage cutoffs (`as_of`) so every probability and signal is scored against out-of-sample reality.

## Quick Start

```bash
make            # Creates .venv, downloads data/forecast.db, starts http://127.0.0.1:8731/
```

`data/forecast.db` is published as an overwritten release asset on [`data-latest`](https://github.com/abenoharukas/forecast-log/releases/tag/data-latest) (never committed to git history) and ships pre-populated with 24 market series, 4 signal markets (`spy`, `qqq`, `ssec`, `ndx`), historical news + multi-model LLM labels, and evaluation runs.

| Command | Description |
|---|---|
| `make` / `make dev` | Start local dashboard server on port `8731` (`make dev PORT=9000` to override) |
| `make refresh` | Incrementally fetch latest Yahoo Finance bars across all 24 symbols and recompute local signals |
| `make test` | Run the offline test suite (`pytest -q`, no network or API keys needed) |
| `make cf-supabase-deploy` / `make cf-supabase-reseed` | Build static assets + incremental sync (or full truncate-and-reload) to **Supabase Postgres** + deploy **Cloudflare Worker** |
| `make supabase-sync` / `make supabase-reseed` | Incremental sync / full reseed to **Supabase Postgres** only (no Worker deploy) |
| `make cf-worker-deploy` / `make cf-worker-dev` | Deploy **Cloudflare Worker** & static assets only (no DB sync) / run local Worker on `8787` |
| `make cf-d1-deploy` / `make cf-d1-reseed` | Legacy **Cloudflare D1** incremental deploy / full reseed |
| `make gh-db-pull` / `make gh-db-pull-force` / `make gh-db-push` | Pull / force-pull / overwrite-push `data/forecast.db` on GitHub Release `data-latest` |
| `make status` / `make stop` / `make help` | Check or stop local server on `PORT`, or print grouped command list |

## Pages & Features

### 1. Cross-Asset Pre-Open Signals (`/`, `/spy`, `/qqq`, `/a-shares`)

Evaluates strictly pre-open (`T-1` closed bars -> day `T` open entry -> `T+2` / `T+4` close settlement) buy and sell calls across S&P 500 (`SPY`), Invesco QQQ (`QQQ`), and next-day Shanghai Composite (`000001.SS`) (`web/points.html`, `cross.py`, `china.py`).

![Cross-Asset Pre-Open Signals](docs/screenshots/signals-ndx.png)

- **Method**: Combines an expanding-z 5-factor pre-open composite (`^TNX` 20d & 5d yield drop, `DX-Y.NYB` 20d weakening, `HYG/TLT` 20d credit appetite, `^VIX` vs. 1y median) with `CPI`/`NFP` pre-release windows, macro/tail vetoes (`^TNX` 5d `>= +15bp`, `USO` 20d `>= +12%`, `^SKEW >= 145`, open gap), role-split dimensionless 5-day potential stretch $S_5 = \ln(C_{T-1}/C_{T-6})/(\sqrt{5}\sigma_{20})$ paired with 20-day log-volume impulse `Vol Z20` (US high-stretch weak-volume divergence veto `S5 >= +1.25 & Vol Z20 < +0.8`; A-share `Vol Z20 >= +1.0` buy resonance with `S5 <= -1.25` deep-oversold pit & National Team broad-ETF `Share Z20 >= +1.5` exemptions), and leverage-weighted inverse-ETF (`SH`/`SDS`, `PSQ`/`QID`) short-volume resonance (`Z20 >= +1.0` confirms `SELL`, `Z20 >= +1.5` preserves short-squeeze `BUY`).
- **Controls**: Switch `SPY` / `QQQ` / `000001.SS`, toggle the **9 US / 9 A-share switches** and boolean rules (`OR`, `>= 2`, `AND`, veto tolerance) in `factors ▾` (`ctxbar.js`), inspect point-in-time cross-asset, `S5 × Vol Z20`, National Team ETF `Z20`, inverse-ETF `Z20`, `^SKEW`, Polymarket, and `DeepSeek × Qwen` evidence on any signal arrow (`#signal-popover`), or debate `BUY` / `SELL` / `HOLD` in the AI group chat (`group_chat.py`).
- **Benchmark**: Out-of-sample (`2015+`) 5-day `BUY` precision reaches `67.9%` on `SPY` (`368` calls, `+8.3 pp` over `59.6%` base rate, avg `+0.68%`), `67.3%` on `QQQ` (`370` calls, `+8.1 pp` over `59.2%` base rate, avg `+1.11%`), and `68.2%` on `000001.SS` (`280` calls, `+13.5 pp` over `54.7%` base rate; `50` oversold-exempt calls hit `70.0%`), while `Short Z20 >= +1.0` resonance lifts out-of-sample `SELL` precision to `65.9%` on `SPY` (`+25.6 pp`), `63.6%` on `QQQ` (`+22.9 pp`), and `62.2%` on `000001.SS` (`+16.9 pp`, 1–3d hit `75.7%`).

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
| `bars` | `(symbol, date)` | Daily `open, high, low, close, volume`, settlement flag `is_closed` (`16:15 ET` / `15:05 CST`), and `fetched_at` across 24 symbols (`164k+` rows). |
| `signals` | `(market, date)` | Pre-open `entry`, 3d/5d outcomes, composite scores, and 53-bit-safe `factors_packed` masks for `spy`, `qqq`, `ssec`, and `ndx` (`LEFT JOIN bars` on read). |
| `news` | `(as_of, doc_id)` | Time-gated historical Wikipedia `Portal:Current events` corpus (`129k+` items) and daily WSJ / CNBC / Fed / SEC / Yahoo RSS fetches. |
| `news_labels` | `(as_of, model, prompt_version)` | Structured `JSONB` / `TEXT` daily news regime, severity, and surprise labels (`6k+` rows across `deepseek-chat`, `deepseek-flash`, `qwen3.8-flash`). |
| `agent_eval` | `(dataset, question_id, predictor)` | Per-question benchmark probabilities, Brier inputs, USD cost, latency, tool calls, and gate violations. |
| `chat_messages` | `(thread_id, seq)` | Persistent market context snapshots, user prompts, and multi-round `DeepSeek × Qwen` stance transcripts. |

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

Detailed notes: [`SUBMISSION.md`](SUBMISSION.md) (executive benchmark brief) · [`docs/agent.md`](docs/agent.md) (agent & anti-leakage design) · [`docs/sim.md`](docs/sim.md) (policy simulator math & backtests) · [`docs/news_ab.md`](docs/news_ab.md) (multi-model news A/B) · [`arch.md`](arch.md) (Cloudflare D1 architecture & commands) · [`deploy/README.md`](deploy/README.md) (Cloudflare Workers + D1).
