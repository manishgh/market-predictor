# Market Predictor — Code Design & Architecture Map

> **Purpose:** This document explains **which code does what, why it exists, who calls it, and how layers depend on one another** across `src/market_predictor/` (`652` Python files, `198,087` lines after Waves 1–3, free-data collectors `1f31300`, and Wave 4A safe-purge on `2026-12-10`). It also serves as a living **Duplication, Monolith, and Dead-Code Register** so every wave keeps the repository converged on one canonical path (`AGENTS.md §2`).

---

## 1. High-Level System Architecture & Boundaries

`market-predictor` is a **Python prediction intelligence engine** for long-only swing and investment horizons. It owns data collection, point-in-time feature construction, model training, validation, shadow scoring, outcome maturation, and model governance. It **never** owns broker orders, live positions, capital sizing, or trade alerts — those belong exclusively to the separate C# trading desk (`trading_flow`).

```mermaid
flowchart LR
  subgraph External["External Data Providers"]
    P1["Alpaca SIP Bars & OPRA"]
    P2["SEC EDGAR Filings & XBRL"]
    P3["Finviz / Alpaca News / IBKR"]
    P4["FRED / FINRA / CBOE VIX / S&P Global"]
  end

  subgraph Foundation["Canonical Foundation (Zero ML Deps)"]
    S["sources/ & collection/ (incl. free_feeds/)"]
    E["core/ & evidence/"]
    U["canonical/ & universe/"]
    CAT["catalysts/"]
  end

  subgraph FeaturesAndML["Canonical Features, Modeling & Cohorts"]
    F["features/ (Zero ML: panel, technical, fundamentals, intraday, signals, options_regime, macro_regime, short_interest)"]
    MOD["modeling/ (purged_cv, estimators, bundles, portfolio)"]
    COH["cohorts/ (training & pre-entry shadow)"]
    SWG["swing/ & investment/"]
  end

  subgraph Legacy["Active Dec 14 Paper/Capture & Frozen Legacy"]
    RL["research_lane/ (32 files: Dec 14 paper tooling)"]
    CML["catalyst_model_lab/ (20 files: D2 capture & audit)"]
    RES["research/ (Frozen Oct–Nov 2026 Astra replay)"]
  end

  subgraph Serve["Strict Governance & V1 HTTP Surfaces"]
    RAPI["research_api/ (/v1/research/* — actionable=false, zero ML at startup)"]
    SERV["serving/ (/v1/predictions — promoted releases only)"]
    GOV["governance/ (Maturation, Drift, Promotion)"]
  end

  subgraph Desk["External Consumer (Separate Repo)"]
    TF["trading_flow (C# Orders, Risk, Execution)"]
  end

  P1 & P2 & P3 & P4 --> S
  S --> U --> CAT --> F --> MOD --> COH
  E -.-> S & U & CAT & F & MOD & COH & Serve
  F & MOD & COH --> RAPI
  MOD & SWG --> SERV
  RAPI & SERV --> GOV
  RAPI -->|"Research Shadow & Signals (actionable=false)"| TF
  SERV -->|"Promoted Predictions (actionable=true only after approval)"| TF
```

### Critical Architectural Guardrail: Code Mainstreaming vs. Model Promotion

Moving tested domain libraries out of `research_lane/`, `research/`, and `catalyst_model_lab/` into shared canonical packages (**Code Mainstreaming**) is **strictly separate** from approving a model to trade live (**Model Promotion**, `AGENTS.md §4.6`):

- **Code Mainstreaming (Waves 1–3 complete):** Removes duplicated calendars, atomic writers, SHA-256 helpers, SEC/news parsers, and portfolio simulators so every cohort uses one verified source of truth.
- **Model Promotion (unchanged):** Remains strictly gated behind prospective forward shadow evidence and explicit owner approval. Every `/v1/research/*` endpoint in `research_api/` enforces `research_only = true` and `actionable = false`, and `tests/test_package_dependency_boundaries.py` enforces that `serving/` never imports `research_api/` or `cohorts/`.

### Mandatory Code-Structure Standards (Enforced Across Waves 1–3)

1. **Self-Describing Names (What It Does, Not Where or When It Started):**
   - Package, module, and class names describe their exact domain job — no milestone prefixes (`w4_`, `d2_`, `step8_`), version suffixes (`v2`, `v3`), or vague grab-bags.
2. **`<= 400` Lines Per File Default:**
   - Every new or refactored module targets **`<= 400` lines** unless a single cohesive contract genuinely requires more.
- **Progress after Waves 1–4A:** All **`107` new/split canonical Python files** created across Waves 1–3 (plus `21` new free-data source/collector/feature files in `1f31300`) remain **`<= 400` lines**. Repo-wide files `> 400` lines fell from **`152` -> `130`**, files `> 1,000` lines fell from **`44` -> `35`**, `research_lane/` shrank from **`35,501` -> `17,230` lines** (`32` files remaining for Dec 14 paper/capture tasks), and `catalyst_model_lab/` shrank from **`17,417` -> `12,844` lines** (`20` files remaining; `-4,573` lines removed from `src/`).

---

## 2. Top-Level Package Directory (`src/market_predictor/`, Post-Wave-4A)

| Package | Files | Lines | What It Does & Why It Exists | Lifecycle Status |
|---|---:|---:|---|---|
| `core/` | 14 | 1,619 | Unified XNYS trading calendar (`calendar.py`), strict TOML run configs & generic exclusions (`run_config.py`, incl. `FreeDataCollectorsRunConfig`), errors (`DataReadinessError`, `SealedPeriodError`), symbols, JSON/path integrity, `90%` RAM guard. Zero ML/network deps. | `canonical` *(unified in Waves 1–2)* |
| `evidence/` | 12 | 2,279 | Content-addressed SHA-256 hashing (`hashing.py`), atomic JSON/text I/O (`io.py`), immutable artifact publication (`publication.py`), strict contracts (`contracts.py`), path containment, and `trial_log.py`. | `canonical` *(unified in Waves 1 & 3)* |
| `canonical/` | 9 | 2,818 | Point-in-time canonical bar, event, and fundamental normalization, causal cutoffs, reconciliation, and parquet/JSON storage. | `canonical` |
| `sources/` | 21 | 6,715 | Pure provider HTTP/file adapters: Alpaca bars/corporate actions/`alpaca_opra_snapshots.py`, SEC EDGAR, Finviz + `finviz_news_parser.py` + `finviz_screener.py`, `fred_macro.py`, `finra_short.py`, `ibkr_short_and_events.py`, GDELT, S&P Global, official filings. Zero collection-orchestration leakage. | `canonical` *(expanded in `1f31300`)* |
| `collection/` | 24 | 9,159 | Leased, resumable raw data collection jobs: Alpaca SIP bars, prospective sessions, broker actions, HTTP receipts, `ictax/` archiver, and `collection/free_feeds/` (FRED, macro ETFs, FINRA short volume/interest, Finviz screener, IBKR borrow/WSH, Alpaca OPRA snapshots). | `canonical` *(expanded in `1f31300`)* |
| `universe/` | 28 | 10,787 | Point-in-time S&P 500 membership/transitions, SEC CIK identity, generic cohort-agnostic `exclusions.py` (`configs/runs/exclusions.toml`), `operating_stocks/`, `sectors/`, and rename-safe `dated_marks/`. | `canonical` *(unified in Wave 2)* |
| `catalysts/` | 31 | 12,260 | Causal issuer news (`issuer_events/news_classifier/`), SEC filings (`sec_filings/content_features/` — Form 4 XML + 8-K/10-K/10-Q signals), and global event context authorities. | `canonical` *(unified in Wave 2)* |
| `features/` | 29 | 6,210 | **Zero-ML causal feature package:** `panel.py`, `technical/` (indicators, predictors, neutralization), `fundamentals/` (SEC `company_facts`, quality scorer, Day-1 earnings confirmation), `intraday/`, `signals/` (Two-Signal Engine), `options_regime/` (VIX term structure + OPRA pricing/bars), `macro_regime/` (FRED HY OAS / 10Y-2Y / HYG-IEF / RSP-SPY), and `short_interest/` (FINRA daily short volume & dissemination-dated short interest). | `canonical` *(created in Waves 2–3, expanded in `1f31300`)* |
| `modeling/` | 33 | 6,149 | Horizon-neutral ML & economics layer: `purged_cv/` (time-block + unseen-issuer CV), `estimators.py` (canonical pickle paths), `bundles/` (lightweight SHA-256 manifest verifier, zero ML at import), `portfolio/` (ONE funded cash-and-shares simulator, `CostModel`, `settlement_ledger`), validation, calibration, ranking economics. | `canonical` *(unified in Wave 3)* |
| `cohorts/` | 34 | 7,960 | Modular three-cohort training (`cohorts/training/`, incl. `macro_shield_loader.py` for 2-of-3 macro stress shielding and `short_interest_guard_loader.py` for causal FINRA `DTC > 10d` crowded-short vetoing) and pre-entry shadow (`cohorts/shadow/`, including zero-ML `snapshot_reader.py` with fail-closed `policy_provenance` and `fillability_guard.py`). Every file `<= 400` lines; zero `research_lane` imports. | `canonical` *(created in Wave 3, expanded with macro & FINRA DTC guards)* |
| `research_api/` | 7 | 1,621 | Explicit V1 research HTTP routes (`/v1/research/*`), always `research_only = true` and `actionable = false`. Imports **zero** `research_lane`, **zero** `xgboost`, and **zero** `sklearn` at startup. | `canonical` *(decoupled in Waves 1–3)* |
| `serving/` | 13 | 4,773 | Fail-closed promoted-release prediction service (`/v1/predictions`), live swing feature builder, snapshot store, investment replay. Enforced isolated from `research_api/` and `cohorts/`. | `canonical` |
| `governance/` | 27 | 8,614 | Post-prediction outcome maturation, rolling performance monitoring, drift checks, and issuer-event/content qualification audits. | `canonical` |
| `commands/` | 29 | 5,758 | Thin Typer CLI registration adapters backing the split `prod`, `collect`, and `research` CLIs (`5` dead commands purged in Wave 4A). | `canonical` |
| `swing/` | 137 | 34,664 | Canonical daily swing contracts, datasets, features, labels, selection, evaluation, and training pipelines. | `canonical` |
| `investment/` | 25 | 6,548 | Separate `63d`/`252d` long-term investment cohort targets, SEC fundamentals, dividend currency resolution, and evaluation. | `canonical` *(research imports removed in Wave 1)* |
| `research_lane/` | 32 | 17,230 | Active Dec 14 paper-experiment tooling (`forward_record`, `forward_evaluate`, `shortlist_*`, `paper_entry_audit`, `live_cohort`) and retained backfills. (`16` unused/facade scripts purged in Wave 4A.) | `overlap_to_unify` *(Wave 4B cutover after Dec 14)* |
| `catalyst_model_lab/` | 20 | 12,844 | Active scheduled D2 pre-close roster & OPRA capture tasks (`preclose_*_task.py`, `prospective_collector.py`, `archive_audit.py`, `historical_cohort.py`). (`11` offline scripts deleted & `fixtures.py` relocated to `tests/support/catalyst_lab_fixtures.py` in Wave 4A.) | `overlap_to_unify` *(keep scheduled tasks until migrated)* |
| `research/` | 60 | 19,751 | Frozen Oct–Nov 2026 Astra swing & investment replay workflows (`124` `_implementation()` source-path hash pins). Zero production packages depend on it. | `legacy_retire` *(frozen historical quarantine)* |
| `edge_rebuild/` | 19 | 9,545 | Residual ER1–ER3 swing materialization and daily combination modules. | `legacy_retire` |
| `intraday/` | 3 | 373 | Retired day-trading package retaining only pinned `contracts/` schemas referenced by historical evidence. | `legacy_retire` |
| *(root loose `.py` files)* | 47 | 10,993 | Entrypoints (`api.py`, `production_cli.py`, `collection_cli.py`, `research_cli.py`, `config.py`, `heavy_jobs.py`, `sentiment.py`) plus older ungrouped release/promotion helpers. | `canonical` / cleanup candidate |

---

## 3. Consolidation Status (Waves 1–4A Complete; Wave 4B Queued After Dec 14)

| Shared Concern / Defect | Pre-Wave-1 State | Post-Wave-4A Status |
|---|---|---|
| **XNYS Calendar & Circular Import** | `catalyst_model_lab <-> research_lane` cycle; duplicate clocks | **RESOLVED (Wave 1):** Single `core/calendar.py`; zero cycle. |
| **Evidence Hashing, Atomic I/O & Publication** | `investment/` & `sources/ictax.py` imported `research.investment_features` | **RESOLVED (Wave 1):** Unified `evidence/{hashing,io,publication,contracts,trial_log}.py`; `ictax` migrated to `collection/ictax/`. |
| **`xgboost`/`sklearn` in `api.py` Startup** | `test_cli_surfaces.py` failed (`xgboost` pulled via `research_api`) | **RESOLVED (Waves 1–3):** Fresh import of `api.py` + `production_cli.py` loads `0` `xgboost`, `0` `sklearn`, `0` `research_lane`. |
| **Model Retention Inventory Drift** | `test_model_artifact_retention.py` failed (`KeyError: 'models'`) | **RESOLVED (Wave 1):** Synced with `configs/research_model_catalog.toml` `[[profiles]]`. |
| **Cohort-Agnostic Exclusions, Universe & Catalysts** | Scattered across `research_lane` & `catalyst_model_lab` (`>1,100L` files) | **RESOLVED (Wave 2):** `core/run_config.py`, `universe/{exclusions,operating_stocks,sectors,dated_marks}`, `catalysts/{issuer_events/news_classifier,sec_filings/content_features}`, `features/` (`46` files, 100% `<= 400L`). |
| **`train_three_cohorts.py` (3,969L) & `three_cohort_shadow.py` (1,603L)** | Unmaintainable monoliths + broken `__main__.Stage2ResidualEstimator` pickle | **RESOLVED (Wave 3):** Split into `modeling/{purged_cv,estimators,bundles,portfolio}` + `cohorts/{training,shadow}` (`55` files, 100% `<= 400L`) and refitted `three_cohort_v1` (`manifest.json` SHA-256 `9b5c10714dc39ecabdcaf2e141c3741238ba7e9d07de1ab9383afd20668b044c`) with 16-digit bit-for-bit metric parity and zero `__main__` pickle paths. |
| **Unused Offline Scripts, Thin Facades & Dead CLI Commands (Wave 4A)** | `16` superseded `research_lane/` facades/scripts, `11` offline `catalyst_model_lab/` harnesses, test `fixtures.py` in `src/`, and `5` dead CLI commands | **DONE (Wave 4A):** Deleted `16` `research_lane/` files (`1,332L`) + `11` `catalyst_model_lab/` files (`3,774L`), relocated `fixtures.py` (`799L`) -> `tests/support/catalyst_lab_fixtures.py`, removed `5` dead CLI commands, deleted `6` obsolete test/support files (`1,111L`), and synced all active docs. Scheduled `.ps1` entrypoints (`32` `research_lane/` + `20` `catalyst_model_lab/` files) untouched. |
| **Active Scheduled Task Cutover (Wave 4B)** | Dec 14 paper experiment (`forward_record`/`evaluate`, `shortlist_*`) & D2 pre-close capture tasks | **QUEUED FOR WAVE 4B (Post-Dec 14):** Migrate scheduled tasks onto `cohorts/shadow/`, `universe/`, and `governance/` once the Dec 14 rolling paper experiment completes. |

---

## 4. Remaining Top Monoliths (`> 1,000` Lines — `35` Files Remaining, Down From `44`)

| File | Lines | Notes / Next Refactor Window |
|---|---:|---|
| `collection/prospective_broker_actions.py` | 3,270 | Active collector; split transport, parser, and reconciliation when reopened. |
| `catalyst_model_lab/archive_audit.py` | 2,682 | Offline lab audit; Wave 4B cleanup candidate. |
| `research_lane/live_cohort.py` | 2,050 | Active live roster authority; split into `universe/live_authorities/` in Wave 4B after Dec 14 paper test. |
| `swing/catalyst_lineage.py` | 1,934 | Frozen swing lineage; keep stable unless reopened. |
| `catalyst_model_lab/historical_cohort.py` | 1,897 | Offline W1–W4 lab; Wave 4B cleanup candidate. |
| `catalyst_model_lab/prospective_collector.py` | 1,658 | Active Windows scheduled capture; keep untouched until migrated in Wave 4B. |
| `research_lane/{forward_evaluate,forward_record}.py` | 1,502 / 1,425 | Active Dec 14 paper experiment; consolidate into `cohorts/shadow/` + `governance/` in Wave 4B. |
| `research_api/three_cohort_service.py` | 888 | Clean candidate to split into `bundle_service.py` + `monitor_service.py` (`<= 400L` each) in a follow-up pass. |
