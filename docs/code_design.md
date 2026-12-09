# Market Predictor — Code Design & Architecture Map

> **Purpose:** This document explains **which code does what, why it exists, who calls it, and how layers depend on one another** across `src/market_predictor/` (`556` Python files, `195,245` lines as of `2026-12-09`). It also acts as a living **Duplication, Monolith, and Dead-Code Register** so every cleanup or refactoring wave converges the repository toward one canonical path (`AGENTS.md §3.2`).

---

## 1. High-Level System Architecture & Boundaries

`market-predictor` is a **Python prediction intelligence engine** for long-only swing and investment horizons. It owns data collection, point-in-time feature construction, model training, validation, shadow scoring, outcome maturation, and model governance. It **never** owns broker orders, live positions, capital sizing, or trade alerts — those belong exclusively to the separate C# trading desk (`trading_flow`).

```mermaid
flowchart LR
  subgraph External["External Data Providers"]
    P1["Alpaca SIP Bars & OPRA"]
    P2["SEC EDGAR Filings & XBRL"]
    P3["Finviz / Alpaca News"]
    P4["CBOE VIX / S&P Global"]
  end

  subgraph CoreData["Canonical Foundation (Zero ML Deps)"]
    S["sources/ & collection/"]
    E["core/ & evidence/"]
    C["canonical/ & universe/"]
    CAT["catalysts/"]
  end

  subgraph ML["Feature Engineering & Modeling"]
    RL["research_lane/ (Active 3-Cohort & Two-Signal)"]
    CML["catalyst_model_lab/ (Earnings/Options Lab & D2 Capture)"]
    MOD["modeling/ & swing/ & investment/"]
    RES["research/ (Frozen Oct–Nov 2026 Astra Replay)"]
  end

  subgraph Serve["Strict Governance & V1 HTTP Surfaces"]
    RAPI["research_api/ (/v1/research/* — actionable=false)"]
    SERV["serving/ (/v1/predictions — promoted releases only)"]
    GOV["governance/ (Maturation, Drift, Promotion)"]
  end

  subgraph Desk["External Consumer (Separate Repo)"]
    TF["trading_flow (C# Orders, Risk, Execution)"]
  end

  P1 & P2 & P3 & P4 --> S
  S --> C --> CAT
  E -.-> S & C & CAT & ML & Serve
  C & CAT --> RL & CML & MOD
  RL & MOD --> RAPI
  MOD --> SERV
  RAPI & SERV --> GOV
  RAPI -->|"Research Shadow & Signals (actionable=false)"| TF
  SERV -->|"Promoted Predictions (actionable=true only after approval)"| TF
```

### Critical Architectural Guardrail: Code Mainstreaming vs. Model Promotion

Moving well-tested code out of `research_lane/`, `research/`, or `catalyst_model_lab/` into shared canonical packages (**Code Mainstreaming**) is **strictly separate** from approving a model to trade live (**Model Promotion**, `AGENTS.md §4.6`):

- **Code Mainstreaming** removes duplicated parsers, calendars, atomic writers, and backtest loops so every cohort uses one verified source of truth.
- **Model Promotion** stays gated behind prospective forward shadow evidence and explicit owner sign-off. The HTTP endpoints under `research_api/` (`/v1/research/*`) remain explicitly tagged `research_only = true` and `actionable = false`, and `serving/` (`/v1/predictions`) never imports `research_api/` or unpromoted bundles.

### Mandatory Code-Structure Standards (User-Approved, December 9)

Every new or refactored package, module, and class in this repository must follow two strict maintainability rules:

1. **Self-Describing Names (What It Does, Not Where or When It Started):**
   - Package, module, and class names must state their exact job in plain domain words — never opaque milestone labels (`w4_`, `d2_`, `step8_`), version suffixes (`v2`, `v3`), or generic grab-bags (`research_lane`, `helpers`, `utils`).
   - Examples: `XnysTradingCalendar`, `SecurityExclusionRegistry`, `SecFilingParser`, `IssuerNewsClassifier`, `FundamentalQualityScorer`, `TwoSignalRankEvaluator`, `PurgedTimeSeriesSplitter`, `FundedPortfolioSimulator`.
2. **`<= 400` Lines Per File Default:**
   - Break modules into focused, cohesive files of **`<= 400` lines** unless a single indivisible algorithm or schema genuinely requires more (and document any exception in this file).
   - Current baseline (`2026-12-09`): **`152` of `556` Python files exceed `400` lines** (`59` of them inside `research_lane/`, `catalyst_model_lab/`, and `research/`), and **`44` exceed `1,000` lines**. Every consolidation wave splits touched files down to `<= 400` lines.

---

## 2. Top-Level Package Directory (`src/market_predictor/`)

Every top-level package is classified into one of three lifecycle states:
- **`canonical`** — Active, authoritative layer in the target architecture.
- **`overlap_to_unify`** — Contains active production-grade logic mixed with duplicated helpers or superseded experiments; targeted for phased consolidation.
- **`legacy_retire`** — Superseded or historical replay code; either frozen for hash-pinned audit evidence or scheduled for removal.

| Package | Files | Lines | What It Does & Why It Exists | Lifecycle Status |
|---|---:|---:|---|---|
| `core/` | 13 | 994 | Shared low-level exceptions (`DataReadinessError`), symbol normalization, JSON/path integrity, `90%` system RAM guard (`runtime_memory.py`), and API prediction contracts. Zero ML or network dependencies. | `canonical` *(extend with unified XNYS `calendar.py` & `run_config.py`)* |
| `evidence/` | 10 | 1,938 | Content-addressed artifact hashing (`json_sha256`), path containment (`EvidencePaths`), atomic I/O, and corpus/snapshot integrity checks. | `canonical` *(absorb 31 atomic-JSON & 40 SHA-256 clones + `publication.py`)* |
| `canonical/` | 9 | 2,818 | Point-in-time canonical bar, event, and fundamental normalization, causal cutoffs, reconciliation, and parquet/JSON storage. | `canonical` |
| `sources/` | 16 | 5,333 | Pure HTTP/file provider adapters for Alpaca bars/corporate actions, SEC EDGAR, Finviz, GDELT, S&P Global, and official filings. | `canonical` *(move `ictax.py` archival job to `collection/`; absorb OPRA & Finviz parsers)* |
| `collection/` | 10 | 6,946 | Leased, resumable raw data collection jobs (Alpaca SIP bars, prospective sessions, broker actions, HTTP receipts). | `canonical` *(absorb `ictax` archival collector)* |
| `universe/` | 14 | 7,866 | Point-in-time S&P 500 membership/transitions, SEC CIK identity authority, issuer-news bridge, and symbol corrections. | `canonical` *(absorb mid-cap filter, sectors, dated marks, D2 roster, generic `exclusions.py`)* |
| `catalysts/` | 22 | 9,907 | Causal issuer news (`issuer_events/`), SEC filings (`sec_filings/`), and macro/global event context authorities. | `canonical` *(absorb `news_catalyst_classifier` & `sec_content_features`)* |
| `modeling/` | 13 | 1,954 | Horizon-neutral ML primitives: time-series validation, calibration, ranking economics, prediction selection, maturation, and strategy contracts. | `canonical` *(absorb `purged_cv`, `cohort_estimators`, `cohort_bundle`, `cohort_portfolio`)* |
| `serving/` | 13 | 4,773 | Fail-closed promoted-release prediction service (`/v1/predictions`), live swing feature builder, snapshot store, and investment replay. | `canonical` *(strictly isolated from `research_api/`)* |
| `governance/` | 27 | 8,614 | Post-prediction outcome maturation, rolling performance monitoring, drift checks, and issuer-event/content qualification audits. | `canonical` |
| `commands/` | 29 | 5,902 | Thin Typer CLI registration adapters backing the split `prod`, `collect`, and `research` CLIs. | `canonical` *(trim retired research commands after Wave 4)* |
| `research_api/` | 7 | 1,614 | Explicit V1 research HTTP routes (`/v1/research/*`), always `research_only = true` and `actionable = false`, serving verified out-of-sample and shadow outputs. | `canonical` *(decouple from `train_three_cohorts`/`beta_neutral` so startup imports zero `xgboost`/`sklearn`)* |
| `swing/` | 137 | 34,657 | Canonical daily swing contracts, datasets, features, labels, selection, evaluation, and training pipelines. | `canonical` *(later pass: align shared feature/evaluation helpers with `features/` & `modeling/`)* |
| `investment/` | 25 | 6,537 | Separate `63d`/`252d` long-term investment cohort targets, SEC fundamentals, dividend currency resolution, and evaluation. | `canonical` *(remove 2 imports of `research.investment_features`)* |
| `research_lane/` | 48 | 35,501 | Active Three-Cohort + Two-Signal + Causal Fundamentals + Pre-Entry Shadow engine **mixed with** 16 superseded Step 1–7 research scripts. | `overlap_to_unify` *(graduate 19 active modules into canonical layers; retire 16 old scripts)* |
| `catalyst_model_lab/` | 32 | 18,666 | S&P 500 overnight earnings/straddle/VIX four-way lab + active D2 pre-close roster & prospective capture tasks; duplicates calendar, hashing, VIX/OPRA, and NAV simulation. | `overlap_to_unify` *(merge shared primitives; keep scheduled capture entrypoints intact until migrated)* |
| `research/` | 60 | 19,778 | Completed Oct–Nov 2026 Astra swing & investment research workflows containing `124` hardcoded `_implementation()` source-path hash pins. | `legacy_retire` *(extract `evidence/publication.py`, then freeze as historical replay quarantine)* |
| `edge_rebuild/` | 19 | 9,545 | Residual ER1–ER3 swing materialization and daily combination modules left over from the earlier edge-rebuild migration. | `legacy_retire` |
| `intraday/` | 4 | 381 | Retired day-trading package retaining only pinned `contracts/` schemas for historical evidence (`AGENTS.md §1`). | `legacy_retire` *(2 zero-reference files ready to delete)* |
| `api/` | 0 | 0 | Empty ghost directory colliding visually with `api.py`. | `legacy_retire` *(delete immediately)* |
| *(root loose `.py` files)* | 47 | 11,509 | Active entrypoints (`api.py`, `production_cli.py`, `collection_cli.py`, `research_cli.py`, `config.py`, `heavy_jobs.py`) alongside older ungrouped governance/release modules (`cli.py`, `promotion_*.py`, `release.py`, `features.py`, `causal_shadow.py`). | `overlap_to_unify` *(keep entrypoints at root; group promotion/release modules into `governance/` later)* |

---

## 3. Deep Dive: The Three Research Packages (`140` Files, `73,945` Lines — `37.9%` of Repo)

### 3.1 `research_lane/` (`48` files, `35,501` lines)
- **Active Canonical Engine (`19` files, ~`15,800` lines — graduate to canonical packages):**
  - *Three-Cohort & Two-Signal Core:* `two_signal_engine.py`, `fundamental_quality.py`, `cohort_estimators.py`, `cohort_bundle.py`, `cohort_portfolio.py`, `purged_cv.py`, `train_three_cohorts.py`, `three_cohort_shadow.py`, `run_config.py`.
  - *Causal Features & Universes:* `panel.py` (imported by 30 modules), `predictors.py`, `indicators.py`, `labels.py`, `company_facts.py`, `sec_content_features.py`, `news_catalyst_classifier.py`, `intraday_confirmation.py`, `midcap_universe_filter.py`, `sector_classification.py`, `settlement_ledger.py`, `prospective_contracts.py`.
  - *Regime, Options & Live Roster:* `vol_regime.py`, `opra_options.py`, `live_cohort.py`.
- **Active Paper-Experiment Tooling (`5` files, ~`4,000` lines — keep until Dec 14 rolling paper test concludes):**
  - `forward_record.py`, `forward_evaluate.py`, `paper_entry_audit.py`, `shortlist_forward.py`, `shortlist_outcomes.py`.
- **Superseded Step 1–7 Exploratory Scripts (`16` files, ~`9,400` lines — decouple & retire):**
  - `scoreboard.py`, `fitted.py`, `reversal.py`, `fundamentals.py`, `news_catalysts.py`, `unadjusted_prices.py`, `sec_filings.py`, `trial_log.py`, `benchmark_tilt.py`, `two_stage.py`, `free_backfill.py`, `wider_universe.py`, `beta_neutral.py`, `core_satellite.py`, `sealed_holdout.py`, `sec_catalyst_model.py`, `run.py`, `spy_direction.py`.
  - *Note:* `train_three_cohorts.py` still imports helper functions from `benchmark_tilt`, `beta_neutral`, `wider_universe`, `predictors`, and `indicators`; extract those helpers first before retiring these scripts.

### 3.2 `catalyst_model_lab/` (`32` files, `18,666` lines)
- **Reusable Canonical Primitives (`7` files, ~`4,300` lines — unify with `core/`, `evidence/`, `universe/`, `features/`):**
  - `calendar_clock.py`, `hashing.py`, `dated_marks.py` (rename-safe CIK-span daily mark resolver — built and tested but currently unwired!), `straddle_features.py`, `option_contract_reference.py`, `schemas.py`, `prospective_manifest.py`, `d2_roster_adapter.py`, `d2_observed_evidence.py`, `d2_session_decision.py`.
- **Active Scheduled Pre-Close Capture (`8` files, ~`4,000` lines — keep untouched while Windows scheduled tasks run):**
  - `preclose_roster.py`, `preclose_roster_task.py`, `preclose_capture_task.py`, `preclose_capture_calendar.py`, `preclose_calendar_archive.py`, `prospective_collector.py`, `prospective_live_collector.py`, `prospective_market_transport.py`.
- **Offline W1–W4 Lab Evaluation & Audit Harnesses (`11` files, ~`8,300` lines):**
  - `archive_audit.py`, `historical_cohort.py`, `historical_comparison.py`, `fixtures.py`, `w4_power_governance.py`, `four_way.py`, `four_way_inputs.py`, `four_way_swaps.py`, `stock_forward.py`, `stock_forward_derived.py`, `stock_monitor.py`, `universe_coverage.py`, `cli.py`.

### 3.3 `research/` (`60` files, `19,778` lines)
- Zero files in `research/` are imported by `research_lane/`, `catalyst_model_lab/`, or `research_api/`.
- Four historical Oct–Nov 2026 clusters: investment research (`15` files), issuer content annotation/review (`15` files), Astra news enrichment/sentiment reuse (`13` files), Astra swing OOF/replay (`13` files), plus `4` SEC clock/document helpers.
- **Why it is frozen rather than deleted in Wave 1:** `124` `_implementation()` calls pin exact `"research/<file>.py"` paths against historical manifest hashes, and `75` test files + ~`50` CLI commands in `tests/fixtures/cli_command_inventory.json` verify them. Extract the 4 shared helpers (`ArtifactReference`, `_object`, `_publish`, `FLAGS`) to `evidence/publication.py` to stop production leaks, then keep `research/` quarantined until formal Astra CLI retirement.

---

## 4. Duplication & Shared-Concern Register

This table lists verified code duplication across the repository and the single canonical home each concern should converge into:

| Shared Concern | Verified Duplication | Canonical Target |
|---|---|---|
| **Atomic JSON & SHA-256 Hashing** | **31** separate `_write_json_atomic` / `_atomic_json` implementations, **40** separate `json_sha256` copies, **10** `file_sha256` copies, and **5** `feature_contract_sha256` copies inside `research_lane/` alone. | `evidence/io.py` & `evidence/hashing.py` |
| **XNYS Calendar & UTC Cutoffs** | `get_xnys_calendar` duplicated (`catalyst_model_lab/calendar_clock.py` vs `research_lane/prospective_contracts.py`), **4** `parse_utc_timestamp` copies, and **17** scattered `exchange_calendars` imports. Causes a live **circular package cycle** (`catalyst_model_lab/preclose_roster.py -> research_lane/live_cohort.py` AND `research_lane/spy_direction.py -> catalyst_model_lab/calendar_clock.py`). | `core/calendar.py` |
| **SEC EDGAR Parsing & CIKs** | **4+** CIK normalizers, **3** separate `company_facts` parsers (`research_lane/company_facts.py`, `investment/sec_facts.py`, `research_lane/midcap_universe_filter.py`), and **6+** submissions/8-K/Form 4/acceptance-timestamp parsers. Highest risk of causal drift. | `sources/sec.py` + `catalysts/sec_filings/` + `features/fundamentals.py` |
| **News / Catalyst Classification & Finviz** | **4** parallel classification engines (`catalysts/issuer_events/classification.py`, `research/news_feature_enrichment.py`, `research_lane/news_catalyst_classifier.py`, `research_lane/news_catalysts.py`) + **3** Finviz auth-redaction / CSV parsers. | `sources/finviz.py` + `catalysts/issuer_events/` |
| **Point-in-Time Universes & Exclusions** | S&P 500 membership read across **6** modules (`universe/sp500/`, `research_lane/{panel,free_backfill,live_cohort}.py`, `catalyst_model_lab/{d2_roster_adapter,prospective_manifest}.py`); mid-cap filters & rename spans split across `research_lane/` and `catalyst_model_lab/dated_marks.py`. | `universe/` + generic `configs/runs/exclusions.toml` |
| **Funded Portfolio & Cost Simulation** | **4** separate backtest/NAV engines (`research_lane/cohort_portfolio.py`, `catalyst_model_lab/historical_comparison.py`, `research_lane/benchmark_tilt.py`, `research_lane/vol_regime.py`). Violates `AGENTS.md §3.2` single cost/accounting source of truth. | `modeling/portfolio.py` |
| **VIX Regime, OPRA Options & Purged CV** | **3** VIX term-structure readers, **2** OPRA options stacks (`research_lane/opra_options.py` vs `catalyst_model_lab/`), **4** walk-forward/purged CV engines, and **3** model-bundle serializers. | `features/options_regime.py`, `sources/alpaca_options.py`, `modeling/{purged_cv,estimators,bundles}.py` |

---

## 5. Unmaintainable Monolith Register (`> 400`-Line Policy; Top `> 1,000`-Line Offenders)

**Policy:** Target **`<= 400` lines per Python file** unless genuinely required by a single cohesive contract or algorithm. Across `src/market_predictor/`, **`152` files exceed `400` lines** (`59` inside `research_lane/`, `catalyst_model_lab/`, and `research/`), and **`44` files exceed `1,000` lines** (`18` inside `research_lane/` and `catalyst_model_lab/`). The top refactoring priorities:

| Priority | File | Lines | Why It Hurts Maintainability | Planned Decomposition (`<= 400L` Target) |
|---:|---|---:|---|---|
| 1 | `research_lane/train_three_cohorts.py` | 3,969 | Mixes dataset loading, feature joins, 3 cohort trainers, CV loops, portfolio audits, report writing, and CLI in one file. | Split into focused `<= 400L` modules under `cohorts/` (`sp500_dataset.py`, `midcap_dataset.py`, `earnings_dataset.py`, `cohort_trainer.py`, `cohort_report_writer.py`, `cli.py`). |
| 2 | `collection/prospective_broker_actions.py` | 3,270 | Combines HTTP transport, action parsing, reconciliation, manifest I/O, and replay (`61` functions). | Separate transport, parser, manifest I/O, and ledger reconciliation (`<= 400L` each). |
| 3 | `catalyst_model_lab/archive_audit.py` | 2,682 | Offline archive scanner duplicating VIX, options, 8-K, and S&P 500 readers. | Reuse canonical `universe/` + `features/options_regime/` loaders and split audit checks. |
| 4 | `research_lane/live_cohort.py` | 2,063 | Combines S&P 500 observed refresh, wider roster extension, exclusions, and authority checks. | Split into `universe/{sp500_observed_refresh,roster_extension,exclusions,authority_verifier,live_panel_builder}.py` (`<= 400L` each). |
| 5 | `swing/catalyst_lineage.py` | 1,934 | Monolithic historical catalyst lineage & replay (`47` functions). | Keep stable; decompose if reopened. |
| 6 | `catalyst_model_lab/historical_cohort.py` | 1,897 | Corporate-action normalizer + 2019–2024 S&P 500 8-K cohort builder. | Share SEC/corporate-action helpers with `catalysts/` + `universe/`. |
| 7 | `catalyst_model_lab/prospective_collector.py` | 1,658 | Offline collector, relay consumer, OPRA parser, and 20-session check. | Extract OPRA parsing into `sources/alpaca_options.py` and split collector stages. |
| 8 | `research_lane/three_cohort_shadow.py` | 1,603 | Shadow snapshot builder, fillability guard, two-signal scoring, and CLI. | Split into `cohorts/shadow/{snapshot_builder,fillability_guard,cli}.py` (`<= 400L` each). |
| 9 | `research_lane/cohort_portfolio.py` | 1,442 | Funded daily-close cash-and-shares engine + reporting metrics. | Split into `modeling/portfolio/{cost_model,lot_ledger,simulator,performance_metrics}.py` (`<= 400L` each). |
| 10 | `research_lane/{forward_evaluate,forward_record}.py` | 1,502 / 1,491 | Prospective paper-test recorder and maturation evaluator. | Consolidate into `cohorts/shadow/` + `governance/` after Dec 14 paper run. |

---

## 6. Dead-Code & Pre-Existing Boundary-Violation Register

### A. Confirmed Zero-Reference Dead Code (Safe Immediate Deletions)
- `src/market_predictor/api/` — empty ghost directory (`0` files).
- `src/market_predictor/intraday/contracts/configs.py` (`324` lines, `0` src refs, `0` test refs).
- `src/market_predictor/intraday/contracts/memory.py` (`5` lines, `0` src refs, `0` test refs).
- `src/market_predictor/core/memory.py` (`22` lines, `0` src refs, `0` test refs).

### B. Unwired / Test-Only Modules (Decide: Wire In or Delete)
- `catalyst_model_lab/dated_marks.py` (`1,151`L, `0` src imports, `1` test) — **Valuable:** rename-safe CIK-span daily mark resolver that should be wired into `universe/dated_marks.py`.
- `catalyst_model_lab/w4_power_governance.py` (`444`L), `research/issuer_annotation_ingestion.py` (`340`L), `serving/bundle.py` (`451`L), `promotion_workflow.py` (`253`L), `catalyst_overlay.py` (`192`L), `model.py` (`169`L), `canonical/symbol_master.py` (`101`L), `swing/features/return_candidate.py` (`96`L), `modeling/calibration.py` (`75`L), `swing/labels/holding_accounting.py` (`66`L), `research_api/server.py` (`26`L).

### C. Pre-Existing Contract / Boundary Test Failures (Tracked for Wave 1 Fix)
1. **`tests/test_cli_surfaces.py` (`xgboost` imported by `api.py`):** `research_api/three_cohort_service.py` imports `research_lane/prospective_contracts.py` and `train_three_cohorts.py` -> `beta_neutral.py` -> `two_stage.py` -> `xgboost`. Fixed by moving XNYS clock to `core/calendar.py` and using lightweight `modeling/bundles.py`.
2. **`tests/test_package_dependency_boundaries.py` (production -> `research`):** `investment/dataset.py`, `investment/dividend_resolution.py`, and `sources/ictax.py` import 4 helper symbols from `research/investment_features.py`. Fixed by moving them to `evidence/publication.py`.
3. **`tests/test_package_dependency_boundaries.py` (`sources/ictax.py` layer violation):** `sources/ictax.py` is a leased archival collection job (imports `heavy_jobs`, `collection.http_records`, `swing.contracts`). Fixed by moving the archival orchestrator to `collection/ictax.py`.
4. **`tests/test_model_artifact_retention.py` (`KeyError: 'models'`):** `configs/research_model_catalog.toml` evolved from `[[models]]` to `[[profiles]]`, while `docs/model_artifact_retention_inventory.json` and the test still expect `models`. Fixed by syncing the inventory and test with `[[profiles]]` + `three_cohort_v1`.

### D. Persisted Bundle Pickle Gotcha (Tracked for Wave 3 Refit)
- `data/research/research_lane/models/three_cohort_v1/midcap_liquid/model.joblib` was serialized prior to commit `d558dfb` with `__main__.Stage2ResidualEstimator`, and `sp500/model.joblib` references `market_predictor.research_lane.two_signal_engine.ContinuousMomentumTwoSignalEstimator`. Moving estimators to `modeling/estimators.py` requires a clean Wave 3 refit (or a bounded read-only class remap in `modeling/bundles.py`) so every saved `.joblib` resolves cleanly out-of-process.
