# Market Predictor

**Market Predictor** is a point-in-time quantitative research and machine-learning engine (Python) for **long-only US equity swing investing** across three distinct cohorts: **S&P 500**, **Liquid Mid-Caps**, and **Overnight Earnings Catalysts**.

> **Product Boundary (`AGENTS.md §1`)**
> `market-predictor` (Python) owns data curation, causal feature engineering, model training, purged cross-validation, prediction serving (`/v1/`), shadow logging, and governance.
> Broker execution, alerts, orders, positions, portfolio risk limits, and final position sizing belong exclusively to **`trading_flow`** (C#).
> Every research bundle is currently marked `research_only = true` and `actionable = false` until prospective shadow verification and promotion gates complete.

---

## System Architecture

```mermaid
flowchart LR
    RAW["Point-in-Time Sources<br/>(Alpaca SIP Bars, SEC EDGAR Filings,<br/>Direct News, CBOE VIX/VIX3M)"]
    CFG["Typed TOML Run Configs<br/>(configs/runs/*.toml)"]
    ML["Three-Cohort ML & Two-Signal Engine<br/>(sp500, midcap_liquid, catalyst_earnings)"]
    SH["Immutable Pre-Entry Shadow Log<br/>(SHA-256 Sealed, actionable = false)"]
    API["Canonical V1 FastAPI Service<br/>(Bearer predictions.read)"]
    TF["trading_flow (C# Desk)<br/>(Alerts, Sizing, Risk, Execution)"]

    RAW --> ML
    CFG --> ML
    ML --> SH
    ML --> API
    SH --> API
    API --> TF
```

---

## Three Equity Cohorts & Headline Findings

Full charts, ablations, risk-vs-return graphs, and an ML terminology glossary live in **[docs/ml_research_and_results.md](docs/ml_research_and_results.md)**.

| Cohort | Eligible Universe | Active Model / Signal | Key Empirical Finding (Executable Next-Open `open[r+1]`, Cost-Adjusted) | Status |
|---|---|---|---|---|
| **`sp500`** | Point-in-time S&P 500 constituents | **Continuous Two-Signal Momentum** (`three_cohort_v1:sp500_continuous_momentum_two_signal`; Signal 1: buy `>= 85%`, hold `>= 65%`; Signal 2: negative SEC/news/`-7%` volume shock/`VIX > VIX3M` exits) | Held-out `2024-05-29..2026-07-08` (vs. SPY `+45.63%`, `-18.76%` MaxDD): **Combined `+120.57%` (`+74.94 pp`)**; **Combined + VIX Shield `+77.79%` (`+32.16 pp`, MaxDD `-16.15%`)**; survives `2x` fees. Live `bundle_scorer_parity = true`. | `research_only` (`actionable = false`) |
| **`midcap_liquid`** | US operating common stocks outside S&P 500 (`>= $2B` mcap, `>= $15M` 20d ADV, `>= $5` close, `0%` binary biotech) | **Factor-Neutral Stage-2 SEC + Decomposed FRED Rate-Transmission Ridge** (`stage2_bn_sec_ridge` + hysteresis buffer `50` + **`Macro 2-of-3`** + **causal `FINRA DTC <= 10d`** + **`3.0x ATR(14)` stop** + **mid-hold SEC dilutive/`4.02` exit**) | Clean next-open retrain (`48ec93c`, `2019-07-10..2024-05-28`, `unresolved_exits = 0`, `portfolio_complete = true`, vs. SPY `+91.50%` / `-33.79%` MaxDD): **100% Mid-Cap (`Macro -> SPY`)** reached **`+280.44%` (`+188.94 pp`, `31.49%`/yr, `6/6` positive yrs, MaxDD `-34.01%`)** at Alpaca `5 bps`/side and **`+225.41%` (`+133.91 pp`, `6/6` yrs)** at `25 bps`/side stress; **100% Mid-Cap (`Macro -> Pure Cash`)** reached **`+158.42%` (`+66.91 pp`, MaxDD `-14.45%`)** at `5 bps`/side. Expanding walk-forward CV lift **`+1.11 pp`/21d (`NW t = 1.71`, `4/5` yrs)**. Live `bundle_scorer_parity = true`. | `research_only` (`actionable = false`) |
| **`catalyst_earnings`** | Fresh BMO/AMC earnings releases + live 5-day Alpaca News | **Advisory Big Double Beat Desk Scorer** (`live_structured_big_double_beat_advisory_v1`: single-article `EPS >= +8%` & `Rev >= +1.5%`, zero guidance cut/miss, Stage-2 `Close > SMA200`, `ADV >= $50M`, `FINRA DTC <= 10d`, Day-1 Midpoint pullback zones) | `2019–2026` forensic study (`11,768` structured events): Big Double Beats + wide stop flipped unseen `2024–2026` to **`+3.33%`/trade (`+1.16 pp` vs. SPY, `n = 318`, `t = 1.56`)**, while Day-1 `09:45 NY` ORB failed (`-0.59%`, `PF 0.84`). Strictly advisory Desk alerts only (zero automated orders). | Advisory only (`actionable = false`) |

---

## Quickstart & Configuration-Driven How-To

### 1. Environment Setup (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e ".[dev,research]"
Copy-Item .env.example .env   # Add ALPACA_API_KEY_ID, ALPACA_API_SECRET_KEY, SEC_USER_AGENT, FINVIZ_ELITE_AUTH
```

### 2. Configuration-Driven Runs (`configs/runs/*.toml`)

All training, evaluation, shadow, free-data collection, exclusion, and API runs are configured via strictly validated TOML files under `configs/runs/` (loaded by `src/market_predictor/core/run_config.py`, with deterministic SHA-256 config hashing):

| Config File | Purpose |
|---|---|
| `configs/runs/three_cohort_train.toml` | Three-cohort training, purged & unseen-issuer CV, and bundle export (`2019-07-09..2024-05-28`) |
| `configs/runs/sp500_two_signal.toml` | S&P 500 continuous momentum + negative-news/shock/VIX exit & configurable `defensive_asset` (`SPY` / `SGOV`) |
| `configs/runs/midcap_liquid.toml` | Mid-cap `$2B+` / `$15M+` ADV factor-neutral SEC Ridge + hysteresis, `macro_2of3` shield, and `max_finra_days_to_cover = 10.0` |
| `configs/runs/exclusions.toml` | Dated, cohort-agnostic forward security exclusion authority (`reason_code`, applied strictly `>= excluded_from_date`) |
| `configs/runs/free_data_collectors.toml` | Free-data feed collection (FRED macro, macro ETFs, CBOE VIX/VIX3M, FINRA short volume/interest, Finviz screener, IBKR borrow, Alpaca OPRA snapshots) |
| `configs/runs/shadow_daily.toml` | Immutable pre-entry shadow snapshot and fillability guard (`actionable = false`) |
| `configs/runs/api_server.toml` | Local `/v1/` FastAPI serving parameters and memory/rate limits |

```powershell
# Run three-cohort training & purged CV from config
.venv\Scripts\python.exe -m market_predictor.cohorts.training --config configs/runs/three_cohort_train.toml

# Collect free macro (FRED/ETFs/CBOE VIX), FINRA short-interest/volume, Finviz screener, and OPRA feeds
.venv\Scripts\python.exe -m market_predictor.collection.free_feeds --config configs/runs/free_data_collectors.toml

# Score tonight's live settled session across all 3 cohorts (SHA-256 sealed, zero broker orders)
.venv\Scripts\python.exe -m market_predictor.commands.live_shadow --mode live --midcap-config configs/runs/midcap_liquid.toml --sp500-config configs/runs/sp500_two_signal.toml --exclusions-config configs/runs/exclusions.toml --fetch-live-bars

# Or run the full unattended nightly pipeline (free_feeds -> live_shadow)
.\scripts\run_nightly_live_shadow.ps1

# Check host RAM / IDE / Language Server headroom or run heavy jobs out-of-process with auto-kill watchdog
.\scripts\check_ide_health.ps1
.\scripts\run_guarded_job.ps1 -FilePath .venv\Scripts\python.exe -Arguments "-m market_predictor.commands.live_shadow --mode live" -JobName shadow
.\scripts\stop_guarded_job.ps1 -All
```

### 3. Run the Canonical `/v1/` API Server

```powershell
$env:API_ENVIRONMENT = "development"
$env:API_AUTH_MODE = "development"
$env:API_DEVELOPMENT_BEARER_TOKEN = "replace-with-a-private-token-at-least-32-chars"
.venv\Scripts\uvicorn.exe market_predictor.api:create_app --factory --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs are available in development mode at `http://127.0.0.1:8000/docs`. See **[docs/research_api.md](docs/research_api.md)** and **[docs/contracts/prediction_api.md](docs/contracts/prediction_api.md)** for full `/v1/` schemas and examples.

### 4. Verification & Quality Gates

```powershell
# Focused unit tests (pass --basetemp on Windows if needed)
.venv\Scripts\pytest.exe tests/test_research_lane_run_config.py tests/test_research_lane_two_signal_engine.py tests/test_research_lane_three_cohort_shadow.py tests/test_research_lane_train_three_cohorts.py tests/test_api_docs_route_parity.py -q

# FastAPI V1 route contract tests
.venv\Scripts\pytest.exe tests/test_research_api_three_cohorts.py tests/test_swing_prediction_api.py -q

# Lint & strict static typing
.venv\Scripts\ruff.exe check src/market_predictor/core src/market_predictor/features src/market_predictor/modeling src/market_predictor/cohorts tests/test_research_lane_run_config.py scripts/generate_ml_results_charts.py
.venv\Scripts\mypy.exe --strict src/market_predictor/core/run_config.py src/market_predictor/modeling/estimators.py src/market_predictor/modeling/bundles/contracts.py src/market_predictor/features/signals/two_signal.py
```

---

## Documentation Map

| Document | Purpose |
|---|---|
| [docs/code_design.md](docs/code_design.md) | Repo-wide code design map: which package does what & why, plus duplication, monolith, and dead-code registers |
| [docs/ml_research_and_results.md](docs/ml_research_and_results.md) | Visual ML research report, 4 reproducible SVG charts, Two-Signal architecture, and plain-English + formal ML glossary |
| [docs/research_api.md](docs/research_api.md) | Complete `/v1/research/cohorts` & Two-Signal API reference, auth, JSON schemas, and PowerShell/curl examples |
| [docs/contracts/prediction_api.md](docs/contracts/prediction_api.md) | Canonical governed `/v1/predictions/swing` contract (`market_predictor.prediction.v1`) for `trading_flow` |
| [AGENTS.md](AGENTS.md) | Mandatory engineering covenant, causality rules, memory ceilings, and governance boundaries |
| [docs/reviews/active_edge_rebuild_handoff.md](docs/reviews/active_edge_rebuild_handoff.md) | Live continuation handoff, verified commits, data retention log, and exact next step |

---

## Repository Layout

```text
configs/
  default.toml                   # Core runtime, universe floors, and serving defaults
  runs/                          # Typed TOML run configs (training, strategies, shadow, API)
docs/
  ml_research_and_results.md     # Visual ML results, charts, and glossary
  assets/charts/                 # Reproducible SVG charts generated from saved results
  contracts/prediction_api.md    # Governed V1 prediction contract for trading_flow
  research_api.md                # V1 research & three-cohort Two-Signal API guide
scripts/
  generate_ml_results_charts.py  # Rebuilds all SVG charts from saved outputs
  run_nightly_live_shadow.ps1    # Canonical nightly free_feeds -> 3-cohort live shadow runner
  run_swing_data_collection.ps1  # Canonical incremental Alpaca/SEC swing data collector
src/market_predictor/            # 16 canonical packages only (zero legacy research_lane/catalyst_model_lab/research/edge_rebuild/intraday)
  api.py                         # Canonical V1 FastAPI application & Bearer/Entra auth (zero ML at startup)
  core/                          # Unified XNYS calendar, typed TOML run configs, errors, 90% RAM guard
  evidence/                      # Content-addressed SHA-256 hashing, atomic I/O, immutable publication
  universe/                      # S&P 500 PIT membership, generic exclusions, operating stocks, sectors, dated marks
  catalysts/                     # Causal issuer news classifier & SEC Form 4 / 8-K / 10-K / 10-Q content features
  features/                      # Zero-ML causal panel, technical, fundamentals, intraday, Two-Signal, options/VIX, macro_regime, short_interest
  modeling/                      # Purged CV, deterministic estimators, SHA-256 bundles, single portfolio simulator
  cohorts/                       # Modular three-cohort training (`cohorts.training`) & live/pre-entry shadow (`cohorts.shadow`)
  research_api/                  # /v1/research/* endpoints (`live_shadow_service`, `three_cohort_service`; actionable=false, zero ML at startup)
  collection/                    # Resumable raw collectors including `collection.free_feeds` (FRED/ETFs/CBOE VIX/FINRA/Finviz/IBKR/OPRA) & `ictax/`
  commands/, canonical/, serving/, governance/, sources/, swing/, investment/
```

---

## Core Invariants

1. **Strict Point-in-Time Causality:** Every feature, membership, filing, and news item must be available strictly at or before the decision cutoff (`available_at_utc <= cutoff_utc`). Unavailable values remain explicit `null` — never silently zero-filled.
2. **Pre-Entry Shadow Clock & Fillability:** Shadow snapshots require `recorded_at_utc < intended_entry_open_utc`, SHA-256 manifest verification, `>= 90%` expected deployment, `<= 2.0 pp` weight distortion, and `0%` binary clinical biotech exposure.
3. **One Canonical `/v1/` Surface:** All HTTP routes stay at `/v1/` with `extra="forbid"`, Bearer token auth (`predictions.read`), and explicit `research_only` / `actionable` flags.
4. **System Resource Safety:** Heavy jobs honor the `90%` host RAM ceiling (`core/runtime_memory.py`) and shared job leases.
