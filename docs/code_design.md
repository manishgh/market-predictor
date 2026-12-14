# Market Predictor — Code Design & Architecture Map

> **Purpose:** This document explains **which code does what, why it exists, who calls it, and how layers depend on one another** across `src/market_predictor/` (`510` Python files, `136,104` lines after Waves 1–4B full legacy retirement on `2026-12-10`). It also serves as a living **Duplication, Monolith, and Dead-Code Register** so every wave keeps the repository converged on one canonical path (`AGENTS.md §2`).

---

## 1. High-Level System Architecture & Boundaries

### Cohort scoring and validation boundaries

| Boundary | Current behavior | Verification still needed |
|---|---|---|
| Issuer and outcome eligibility | The wider roster maps MPLX to Western Refining. `modeling/purged_cv/rank_metrics.py` filters missing returns before selecting the top basket. The portfolio simulator separately marks unresolved exits incomplete. | Verify dated security identity. Freeze the selected basket before checking outcomes. Preserve missing labels and report incomplete results separately from diagnostics that exclude issuers. |
| Training to nightly shadow | The nightly rules in `live_cohort_scorers.py` and `live_earnings_scorer.py` have their own `scorer_identity` and declare `bundle_scorer_parity = false` in the snapshot metadata. | Evaluate the rules under their own identity. Require equal scores, ranks and weights on dated inputs before attributing results to a fitted bundle. |
| Market data to eligibility | S&P and midcap no longer substitute screener prices for absent SIP histories. The enabled DTC guard blocks new midcap buys with missing days to cover. Earnings requires confirmed liquidity and trend. | Require the decision session's bar. `live_market_metrics.py` still marks recent older histories available. Test provider-wide failures separately from isolated bad symbols. |
| Availability clocks | Post-close Finviz data is valid when observed by the nightly decision and strictly before entry. Membership rejects null availability when its column exists. | Enforce valid observation times and a recorded information cutoff in `live_data_loader.py`. Require membership availability or an explicit dated authority. Distinguish retrospective snapshots from prospective evidence. |
| Validation | Purged and embargoed folds test generalization across disjoint blocks. Unseen-issuer ranks and factor-neutral targets now use training rows within each fold. | Complement these with prior-only walk-forward evaluation using matured outcomes. Rebuild decision-close labels and portfolio entries on the next executable interval with matched SPY and peer returns. |
| Gate to bundle | `training/runner.py` prefers the macro plus DTC row but falls back to macro-only or VIX. `training/report_writer.py` always persists the VIX-only midcap summary. | Bind one required policy key to both outputs. If the required row is missing, report unavailable evidence and prevent acceptance. |

The [active handoff](reviews/active_edge_rebuild_handoff.md) records the affected evidence. A valid file digest establishes file integrity only.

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
- **Progress after Wave 4B (Full Legacy Purge):** All **`107+` new/split canonical Python files** remain `<= 400` lines, and **all 5 legacy packages (`research_lane/`, `catalyst_model_lab/`, `research/`, `edge_rebuild/`, `intraday/`) + `4` dead root files + `6` legacy command modules + `6` retired `.ps1` scripts have been deleted** (`-104,542` lines removed across the repository; `src/` reduced to `510` files / `136,104` lines; `0` legacy imports enforced by `tests/test_package_dependency_boundaries.py`).

---

## 2. Top-Level Package Directory (`src/market_predictor/`, Post-Wave-4B)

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
| `cohorts/` | 39 | 9,530 | Modular three-cohort training (`cohorts/training/`, incl. `macro_shield_loader.py` and `short_interest_guard_loader.py`) and live/pre-entry shadow (`cohorts/shadow/`, incl. `live_data_loader.py`, `live_risk_guards_loader.py`, `live_market_metrics.py`, `live_cohort_scorers.py`, `live_scorer.py`, zero-ML `snapshot_reader.py`, and `fillability_guard.py`). Every file `<= 400` lines; zero legacy/source/config imports. | `canonical` *(created in Wave 3, expanded with live 3-cohort scorer in Wave A)* |
| `research_api/` | 8 | 1,960 | Explicit V1 research HTTP routes (`/v1/research/*`, incl. `live_shadow_service.py` serving live 3-cohort `/latest-shadow` and `/monitor` with fail-closed SHA-256 verification), always `research_only = true` and `actionable = false`. Imports **zero** legacy packages, **zero** `xgboost`, and **zero** `sklearn` at startup. | `canonical` *(decoupled in Waves 1–3, live shadow enriched in Wave A)* |
| `serving/` | 13 | 4,773 | Fail-closed promoted-release prediction service (`/v1/predictions`), live swing feature builder, snapshot store, investment replay. Enforced isolated from `research_api/` and `cohorts/`. | `canonical` |
| `governance/` | 27 | 8,614 | Post-prediction outcome maturation, rolling performance monitoring, drift checks, and issuer-event/content qualification audits. | `canonical` |
| `commands/` | 23 | 4,050 | Thin Typer CLI registration adapters backing the split `prod`, `collect`, and `research` CLIs (`6` legacy command modules & `28` legacy subcommands removed in Wave 4B). | `canonical` |
| `swing/` | 137 | 34,664 | Canonical daily swing contracts, datasets, features, labels, selection, evaluation, and training pipelines. | `canonical` |
| `investment/` | 25 | 6,548 | Separate `63d`/`252d` long-term investment cohort targets, SEC fundamentals, dividend currency resolution, and evaluation. | `canonical` *(research imports removed in Wave 1)* |
| *(root loose `.py` files)* | 43 | 9,900 | Entrypoints (`api.py`, `production_cli.py`, `collection_cli.py`, `research_cli.py`, `config.py`, `heavy_jobs.py`, `sentiment.py`) plus active release/promotion/governance helpers (`4` dead root files deleted in Wave 4B). | `canonical` |

---

## 3. Consolidation Status (Waves 1–4B Complete — Zero Legacy Packages Remaining)

| Shared Concern / Defect | Pre-Wave-1 State | Post-Wave-4B Status |
|---|---|---|
| **XNYS Calendar & Circular Import** | `catalyst_model_lab <-> research_lane` cycle; duplicate clocks | **RESOLVED (Wave 1):** Single `core/calendar.py`; zero cycle. |
| **Evidence Hashing, Atomic I/O & Publication** | `investment/` & `sources/ictax.py` imported `research.investment_features` | **RESOLVED (Wave 1):** Unified `evidence/{hashing,io,publication,contracts,trial_log}.py`; `ictax` migrated to `collection/ictax/`. |
| **`xgboost`/`sklearn` in `api.py` Startup** | `test_cli_surfaces.py` failed (`xgboost` pulled via `research_api`) | **RESOLVED (Waves 1–3):** Fresh import of `api.py` + `production_cli.py` loads `0` `xgboost`, `0` `sklearn`, `0` legacy modules. |
| **Model Retention Inventory Drift** | `test_model_artifact_retention.py` failed (`KeyError: 'models'`) | **RESOLVED (Wave 1):** Synced with `configs/research_model_catalog.toml` `[[profiles]]`. |
| **Cohort-Agnostic Exclusions, Universe & Catalysts** | Scattered across `research_lane` & `catalyst_model_lab` (`>1,100L` files) | **RESOLVED (Wave 2):** `core/run_config.py`, `universe/{exclusions,operating_stocks,sectors,dated_marks}`, `catalysts/{issuer_events/news_classifier,sec_filings/content_features}`, `features/` (`46` files, 100% `<= 400L`). |
| **`train_three_cohorts.py` (3,969L) & `three_cohort_shadow.py` (1,603L)** | Unmaintainable monoliths + broken `__main__.Stage2ResidualEstimator` pickle | **RESOLVED (Wave 3 + Dec 10 Retrain):** Split into `modeling/{purged_cv,estimators,bundles,portfolio}` + `cohorts/{training,shadow}` (100% `<= 400L`); refitted `three_cohort_v1` (`manifest.json` SHA-256 `fe32f6eca646157ca31f3fb7a72dd483fd7548a27a687e2f53ead25cf284c8bc`) with `Macro 2-of-3` + `FINRA DTC > 10d` guards. |
| **Full Legacy Package & Dead Code Retirement (Wave 4A + 4B)** | `research_lane/`, `catalyst_model_lab/`, `research/`, `edge_rebuild/`, `intraday/`, legacy `.ps1` scripts & obsolete tests | **DONE (Wave 4B, Dec 10):** Closed `sector-five-20261127` paper basket (`data/reports/sector_five_20261127_final_exit_20261210.json`), disabled legacy scheduled tasks, and deleted all 5 legacy packages (`134` `.py` files), `4` dead root files, `6` legacy command modules, `6` legacy `.ps1` scripts, and `126` legacy test files (`-104k` lines). `data/raw/`, `data/canonical/`, `data/reports/`, and `three_cohort_v1` preserved 100% untouched. |

---

## 4. Remaining Top Monoliths (`> 1,000` Lines — `20` Files Remaining, Down From `44`)

| File | Lines | Notes / Next Refactor Window |
|---|---:|---|
| `collection/prospective_broker_actions.py` | 3,270 | Active collector; split transport, parser, and reconciliation when reopened. |
| `swing/catalyst_lineage.py` | 1,934 | Frozen swing lineage; keep stable unless reopened. |
| `swing/features/catalyst_decision_authority.py` | 1,565 | Active swing catalyst authority; split when reopened. |
| `swing/datasets/issuer_event_family_cohort.py` | 1,528 | Active issuer-event cohort builder; split when reopened. |
| `sources/spglobal/archive.py` | 1,440 | S&P Global archive reader; split when reopened. |
| `research_api/three_cohort_service.py` | 907 | Live shadow logic already extracted to `live_shadow_service.py` (`339L`); split remaining bundle/monitor helpers when reopened. |
