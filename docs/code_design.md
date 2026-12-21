# Market Predictor — Code Design & Architecture Map

## Research signals for industry and issuer news

The shadow loader uses dated Finviz industry membership, SPY and the other members of each industry. The prior available screener supplies membership when the current file arrived after the close. The market context module requires at least three peers and at least half the group. It records median return, fraction advancing, and the stock's relative returns under `catalyst_news_signal.market_context`. The nightly measure compares recovery with SPY using closing prices. The intraday function accepts completed, timestamped minutes and an explicit benchmark. It only measures recovery after a reported downgrade when a prior reference and subsequent decline are observable. The two comparisons use different clocks.

The news classifier's market events module separates target revisions, speculative pre-earnings previews (`speculative_earnings_ids`), rating actions, commercial commitments and peer export reports. The signed historical feature vectors are unchanged. The research signal does not override the earnings restriction or authorize orders. The existing horizon rank remains a separate measure.

> **Purpose:** This document explains **which code does what, why it exists, who calls it, and how layers depend on one another** across `src/market_predictor/` (`510` Python files, `136,104` lines after Waves 1–4B full legacy retirement on `2026-12-10`). It also serves as a living **Duplication, Monolith, and Dead-Code Register** so every wave keeps the repository converged on one canonical path (`AGENTS.md §2`).

---

## 1. High-Level System Architecture & Boundaries

### Cohort scoring and validation boundaries

| Boundary | Current behavior | Verification status |
|---|---|---|
| Issuer and outcome eligibility | `universe/operating_stocks/roster_identity_overrides.py` remaps `MPLX` (`0001339048` -> `0001552000`, `MPLX LP`, SIC `4610`) prior to price/filing joins so `MPLX` is deterministically excluded as `excluded_mlp_or_partnership`. `universe/operating_stocks/share_count_guard.py` enforces plausible SEC XBRL share-count bounds (`10,000 <= shares <= 100B`), dated `SPLIT_RATIO_TAG` (`StockholdersEquityNoteStockSplitConversionRatio1`) forward/reverse split-evidence rebasing, causal `WeightedAverage` cross-tag corroboration (`<= 15%`), `>= 25x` / `<= 1/25x` causal trailing-median & `WeightedAverage` scaling-spike rejection with clean cross-tag fallback, and `$20T` market-cap ceiling. `universe/operating_stocks/spinoff_adjustments.py` applies the SEC Form 8-K-verified `2023-10-17` `NCR -> VYX + 0.5 NATL` spin-off adjustment (`16.50 / 26.75` price factor, inverse volume factor preserving dollar volume; strictly inactive before `2023-10-17`). `modeling/purged_cv/rank_metrics.py` freezes top-K picks before checking outcomes and reports unresolved picks/baskets separately. `configs/runs/sec_documentary_settlements.json` resolves `CTB`, `PLAN`, `ONEM`, `IAA` (plus `CERN`, `NLSN`, `ABMD`) from SHA-256-verified archived SEC Form 8-K Item 2.01 filings (`unresolved_exits == 0`, `portfolio_complete == true`). | Verified in `tests/test_share_count_splits.py`, `tests/test_research_lane_midcap_universe_filter.py`, `tests/test_midcap_drawdown_risk_controls.py`, `tests/test_research_lane_purged_cv.py`, `tests/test_research_lane_settlement_ledger.py`, `tests/test_next_open_retrain_invariants.py`, and clean retrain `81a3c6e`. |
| Training to nightly shadow | `features/live_cohorts/` builds zero-ML causal cross-sectional features (`available_at_utc <= cutoff_utc`, explicit `NaN` missingness, including `8-K Item 4.02` accounting-distress forwarding), and `cohorts/shadow/{bundle_estimator_scorer,live_cohort_scorers,live_scorer}.py` scores `sp500` and `midcap_liquid` directly with the SHA-256-verified `three_cohort_v1` `.joblib` estimators (`bundle_scorer_parity = true`), while keeping `catalyst_earnings` declared as `live_structured_big_double_beat_advisory_v1`. `research_api/live_shadow_service.py` preserves `midcap_liquid` Stage-2 `top_k / hold_rank_buffer` hysteresis bands during `POST /v1/research/cohorts/monitor`. | Verified on future-poisoned dated OOS replay, live distress/monitor parity, and real `three_cohort_v1` historical date replay in `tests/test_live_bundle_replay_parity.py` and `tests/test_midcap_drawdown_risk_controls.py`. |
| Market data to eligibility | `sp500` and `midcap_liquid` require a valid decision-session SIP bar (`has_decision_day_bar`) and withhold weights fail-closed on missing or stale bars. Both historical training (`load_causal_midcap_dtc_guard_sets`, `<= 60d` freshness) and live scoring (`load_live_finra_dtc`) withhold entries fail-closed when FINRA DTC is missing, stale, or `> 10d`. | Verified in `tests/test_cohorts_live_shadow_scorer.py`, `tests/test_cohorts_finra_dtc_guard.py`, and `tests/test_next_open_retrain_invariants.py`. |
| Availability clocks | Post-close Finviz snapshots require valid `observed_at_utc < intended_entry_open_utc`. Daily SIP bars (`alpaca_bars_fetcher.py`) stamp actual XNYS `session_close_utc` (including early closes) onto `available_at_utc`, and `available_daily_bars` checks timezone-aware timestamps against the cutoff for nightly bars and standalone decay replays. Decay ignores untimed bars. Repeated page tokens invalidate the affected batch. Live Alpaca news (`alpaca_news_fetcher.py`) enforces complete 60-XNYS-session coverage (`batch_size = 20` with sub-batch bisection, `max_pages_per_batch = 500`, `decay_lookback_days = 110`) and fails closed with `DataReadinessError` on incomplete batches. Membership enforces `available_at_utc <= session_close_utc`. Pre-entry clock rejects `recorded_at_utc >= intended_entry_open_utc` unless `allow_retrospective_replay=True` is explicitly passed for audit replay. | Verified in `tests/test_live_alpaca_coverage.py`, `tests/test_catalyst_decay.py`, `tests/test_cohorts_live_shadow_scorer.py`, and `tests/test_live_bundle_replay_parity.py`. |
| Validation | Cross-sectional (`open[r+1] -> open[r+1+21]`) and Day-1-confirmed historical earnings (`open[r+1] -> open[r+1+10]`, `decision_date < entry_date < exit_date`) training labels and portfolio simulation align to executable next-open intervals with matched `SPY` and peer windows (transaction costs charged once), plus strictly causal intra-window `t - 1` close -> `t` open exits (`modeling/portfolio/intra_window_exits.py`: `3.0x ATR(14)` stop-loss, mid-hold SEC dilutive/`4.02` exit, and mid-tranche `Macro 2-of-3` exit). Missing future prices leave outcomes unresolved. The legacy extension supplies only Day-1 excess returns and stays outside the Day-2 evaluation. Reports include purged time-block, unseen-issuer and expanding walk-forward CV (`modeling/purged_cv/walk_forward.py`). | Covered by `tests/test_earnings_dataset_execution_clock.py`, `tests/test_midcap_drawdown_risk_controls.py` and `tests/test_next_open_retrain_invariants.py`. The persisted training report predates the new earnings clock. |
| Gate to bundle | `cohorts/training/{midcap_risk_overlays,runner,report_writer}.py` bind `midcap_liquid` strictly to `standalone_midcap_buffered_macro_2of3_dtc_veto_alpaca_5bps` (`5 bps`/side) and `standalone_midcap_buffered_macro_2of3_dtc_veto_stress_25bps` (`25 bps`/side) alongside companion `Macro 2-of-3 -> Pure Cash (0%)` + mid-tranche macro exit portfolios (`standalone_midcap_macro_2of3_cash_midtranche_atr_stop_*`), with zero fallback to VIX-only. | Verified in `tests/test_midcap_drawdown_risk_controls.py`, `tests/test_next_open_retrain_invariants.py`, and `three_cohort_v1` (`manifest.json` SHA-256 `e3f6be93b5c02ec86e2b8f2d6aa38e6c256c13d55c8cf4dfe9e623698767270c`). |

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
| `universe/` | 30 | 11,030 | Point-in-time S&P 500 membership/transitions, SEC CIK identity, generic cohort-agnostic `exclusions.py` (`configs/runs/exclusions.toml`), `operating_stocks/` (incl. dated CIK overrides & `spinoff_adjustments.py`), `sectors/`, and rename-safe `dated_marks/`. | `canonical` *(unified in Wave 2, identity & spin-off hardened Dec 14)* |
| `catalysts/` | 31 | 12,260 | Causal issuer news (`issuer_events/news_classifier/`), SEC filings (`sec_filings/content_features/` — Form 4 XML + 8-K/10-K/10-Q signals), and global event context authorities. | `canonical` *(unified in Wave 2)* |
| `features/` | 34 | 7,422 | **Zero-ML causal feature package:** `panel.py`, `technical/` (indicators, predictors, neutralization), `fundamentals/` (SEC `company_facts`, quality scorer, Day-1 earnings confirmation), `intraday/`, `signals/` (Two-Signal Engine), `live_cohorts/` (canonical live/replay `sp500` & `midcap_liquid` cross-sectional feature builder matching training bit-for-bit), `options_regime/`, `macro_regime/`, and `short_interest/`. | `canonical` *(expanded with `live_cohorts/` on Dec 14)* |
| `modeling/` | 35 | 6,530 | Horizon-neutral ML & economics layer: `purged_cv/` (purged time-block, unseen-issuer, and prior-only `walk_forward.py` CV with frozen top-K ranking), `estimators.py` (canonical pickle paths), `bundles/` (lightweight SHA-256 manifest verifier, zero ML at import), `portfolio/` (ONE funded next-open / daily-close cash-and-shares simulator, `intra_window_exits.py` causal `3.0x ATR(14)` / adverse-SEC / mid-tranche macro exits, `CostModel`, `settlement_ledger` incl. `cash_and_stock_merger`), validation, calibration, ranking economics. | `canonical` *(next-open + walk-forward + causal intra-window exits added Dec 14)* |
| `cohorts/` | 41 | 9,920 | Modular three-cohort training (`cohorts/training/`, incl. `macro_shield_loader.py`, fail-closed `short_interest_guard_loader.py`, and `midcap_risk_overlays.py` evaluating both `Macro -> SPY` and `Macro -> Pure Cash` portfolios) and live/pre-entry shadow (`cohorts/shadow/`, incl. `bundle_estimator_scorer.py` loading verified `.joblib` estimators with `bundle_scorer_parity = true`, `live_data_loader.py`, `live_risk_guards_loader.py`, `live_market_metrics.py`, `live_cohort_scorers.py`, `live_scorer.py`, zero-ML `snapshot_reader.py`, and `fillability_guard.py`). Every file `<= 400` lines; zero legacy/source/config imports. | `canonical` *(live `.joblib` bundle parity & risk overlays wired Dec 14)* |
| `research_api/` | 5 | 1,475 | Single canonical V1 HTTP API surface (`/v1/research/cohorts`, `/predict`, `/latest-shadow`, `/monitor` plus bundle/shadow health via `errors.py`, `routes.py`, `three_cohort_service.py`, `live_shadow_service.py`), always `research_only = true` and `actionable = false`. Legacy 6-model return endpoints (`/v1/research/{models,predict,forecast}`) and `/v1/predictions/swing` were retired on `2026-12-19`. Imports **zero** legacy packages, **zero** `xgboost`, and **zero** `sklearn` at startup. | `canonical` *(single V1 Three-Cohort surface, Dec 19)* |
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
