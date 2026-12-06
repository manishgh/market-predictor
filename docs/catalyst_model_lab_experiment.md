# Catalyst Model Lab · Overnight Earnings Options & VIX Research Specification

## Options test scope

The universe is the point-in-time S&P 500, with no separate market-cap minimum. The historical options experiment includes every decision-eligible overnight earnings episode in that universe. Build the candidate inventory first, measure pre-release options coverage across all names, then compare top-five membership and after-cost outcomes with and without options on fully covered dates. A narrower research universe requires an explicit owner decision. [Run the whole-universe comparison](catalyst_model_lab/offline_four_way.md)

The earlier May 29 equity model and its June–November backtest remain the baseline for the original strategy. The four-way options experiment evaluates a separate candidate model. [Earlier model and portfolio results](reviews/active_edge_rebuild_handoff.md#junenovember-2026-historical-backtest)

## Study baseline

- **Canonical Source of Truth:** `C:\project\market-predictor` (`src/market_predictor/catalyst_model_lab/`, `src/market_predictor/commands/catalyst_model_lab.py`, `tests/catalyst_model_lab/`)
- **Migrated From Reviewed Lab Commit:** `c8a80424aaad7d2947d082abb2b5125d3aebcfce` (`C:\project\catalyst-model-lab`)
- **Frozen Protocol Authority:** [PLAN.md](catalyst_model_lab/PLAN.md) (`SHA-256 = f5f10564047690f464aaa87e6d2306c98f4a1de1d47ad2be8b38f7a62044b7d2`)
- **Carried-Over Baseline Evidence:**
  - Milestone 1 Archive Audit: [coverage_report.json](catalyst_model_lab/baselines/milestone1/coverage_report.json) (`report_sha256 = 50fab3d6af12ef45621f22a358f76eaf8bc1270ca7f59d0a1eeed2380f9d6eaa`), [synthetic_acceptance_output.json](catalyst_model_lab/baselines/milestone1/synthetic_acceptance_output.json) (`output_sha256 = f0029cdf584dc09b5b5000a6b849d83a3f0c520f6f5d1414ad8bbf91f68ed3fa`)
  - Historical `2019-07-09 .. 2024-05-28` Cohort Reconciliation: [cohort_reconciliation_report.json](catalyst_model_lab/baselines/historical_dev/cohort_reconciliation_report.json) (`report_sha256 = a007409becccf754a5041a12e9320c3d88449ccc3d1da8ca49892c114dedb326`, `episodes_jsonl_sha256 = f1a7756338f564456484d0252e4a84d3e906edc46512bc691a3d506ef1d09479`)
  - Historical Development `Arm A` vs `Arm C` Comparison: [vix_comparison_report.json](catalyst_model_lab/baselines/historical_dev/vix_comparison_report.json) (`report_sha256 = 886c35fc4a4719d7558112efc1391ae99d0cc255c59693cfa16bc120f2c88fbc`, `oof_predictions_jsonl_sha256 = a6d50dc04e159bf4150d254d5c99d33d7403c2f654c6387561448f387ce16232`)
  - Verified S&P 500 Point-in-Time Roster Baseline (`2026-07-08`): [sp500_manifest_20260708.json](catalyst_model_lab/baselines/sp500_manifest_20260708.json) (`manifest_sha256 = e8acb23da0a17bc04c19ea9ccd0a7fe49a2d33b6354f4ce6e9399292558c9bc9`)

---

## 1. Experiment Status & Explicit Governance Boundaries

1. **Research-Only Scope:** All migrated capabilities belong strictly to Market Predictor's offline/prospective research surface (`market-predictor-research`). **Production model promotion remains a separate decision** requiring independent top-five selection, executable after-cost return, and drawdown qualification.
2. **Existing Paper Worker Untouched:** The existing Alpaca paper worker, forward-research scoring scripts, and scheduled tasks are completely untouched by this workflow. Every prospective replay module enforces `BROKER_ENABLED = False` (`BrokerDisabledError` on any order, account, position, or competing news WebSocket endpoint).
3. **Open Gates (`W4` Open, `W6` Live Capture On Hold):**
   - **`W1–W3` & `W5a–W5b` (Complete Offline):** Feature builder, duplicate-quote receipt deduplication, reconciled `3,545 -> 3,230` historical cohort, causal `Arm A` vs `Arm C` diagnostics, point-in-time S&P 500 + permanent SEC CIK manifest builder, and broker-disabled OPRA/SIP prospective replay harness are verified offline.
   - **`W4` Sample-Size Lock (`OPEN_PENDING_REVIEW`, `prospective_sample_size_locked = false`):** Historical daily-bar `Arm C − Arm A` lift is near zero (`+0.02 bps/d` linear, `-0.33 bps/d` boosted at `20 bps`) with negative one-sided 95% lower bounds (`-0.08` and `-0.68 bps/d`) and low top-5 swap frequency (`9 / 718` linear sessions, `109 / 718` boosted sessions). Prospective `Arm B − Arm A` sample size is **not** locked from `C − A` and awaits empirical usable-straddle coverage from the `20`-session S&P 500 check (`W6`, outcomes unread).
   - **`W6` Live Prospective Capture (`ON HOLD`):** Remains gated on:
     1. **`D2` Post-Archive Roster History.** Each entry session requires an eligible published decision covering the gaps after `2026-07-08`. All observed evidence must reach the collector by the roster freeze, 20 minutes before the prior XNYS close.
     2. **`D3-1` Technical Feed Entitlement.** The owner must confirm the documented Alpaca data host and endpoints returned fresh two-sided OPRA quotes for a listed, unexpired OCC contract and SIP quotes for its underlying in a regular XNYS session.
     3. **`D3-2` Retention and Replay Rights.** Before actual raw capture, the owner must document account-specific rights for both feeds, the subscriber class, permitted users and storage, retention duration, research replay and deletion obligations. Offline derived replay and synthetic tests can run while those terms are pending.

---

### December 6 study status

Train on older historical earnings events, tune on a later validation period,
and freeze the full specification before scoring an untouched historical test
period. Purge overlapping ten-session outcome windows at each boundary.
Evaluate stock selection against the same baseline and matched SPY after costs.
Forward testing follows successful historical validation and owner review.
The new Windows earnings collector is disabled and the forward reporting schedule is paused.

The existing `MarketPredictorCatalystRosterPreClose` task freezes membership.
The installed `MarketPredictorCatalystEarningsPreCloseCapture` task reads the earnings calendar
from `V:/trading_flow/data/tradingflow.db` and uses the existing Alpaca subscription.
The repository copy of that database stopped at November 16.

The collector requests contract definitions and pre-close OPRA and SIP quotes for
the scheduled earnings candidates across the dated S&P 500 membership.
It records missing inputs for each candidate and checks whether both option legs
and the underlying meet the frozen timing, identity, and price rules. The
decision still requires a subsequently confirmed earnings release. The scheduled
mode uses OPRA and SIP responses in memory and saves the implied move, observation
times, counts and coverage status. It works with the existing API credentials.
Find the derived features and scheduler receipts under
`data/runtime/catalyst_lab_collector/derived_preclose_capture`.
On interrupted runs Windows releases the collector lock.

For December 7 entry the December 4 window was missed. The December 6 check found AES and TECH in the
independent list where the official changes put SN and RKT. A future acquisition
must establish the roster before its own cutoff. The optional `raw_w6` mode
reads the D3 record from `data/runtime/catalyst_lab_collector/d3_signoff.json`.
The December 3 access check verified the live feeds. The raw archive remains on hold.

W6 measures coverage for 20 sessions with outcomes hidden. A forward economic
comparison requires frozen models, complete date-matched rankings and mature
stock and SPY executions. [Comparison inputs and run instructions](catalyst_model_lab/offline_four_way.md)

## 2. Architecture & Reuse Map Inside Market Predictor

| Capability | Destination Module | Reused Market Predictor Primitives | Material Differences Requiring Dedicated Lab Logic |
| --- | --- | --- | --- |
| **XNYS Calendar & Overnight Windows** | `src/market_predictor/catalyst_model_lab/calendar_clock.py` | `market_predictor.core.time.utc_datetime`, `exchange_calendars` (`XNYS`) | Enforces frozen `PLAN.md` §1 `[prior_close - 5m, prior_close]` closing window, `<= 60s` predetermined XNYS close anchor (including `13:00 NY` early closes), and `entry_open + 5m` (`09:35 NY`) decision cutoff (`research_lane/opra_options.py` uses a 15-minute `5Min`-bar window). |
| **Canonical Hashing & File Integrity** | `src/market_predictor/catalyst_model_lab/hashing.py` | `market_predictor.canonical.store.file_sha256` | Adds `canonical_json_bytes` with `allow_nan=False` so non-finite floats fail closed during JSONL/manifest hashing. |
| **Pre-Release Straddle, Gap & VIX Features** | `src/market_predictor/catalyst_model_lab/straddle_features.py`, `schemas.py`, `fixtures.py` | `data/research/research_lane/cboe_vol_indices/cboe_daily.parquet` | Requires raw two-sided `feed=opra` quotes (`1 <= DTE <= 14`, `<= 20%` spread, `<= 60s` leg skew, `<= 5s` SIP spot skew, earliest-valid-receipt duplicate resolution, share-unit corporate-action reconciliation) rather than `1Day`/`5Min` option bars or Black-Scholes IV. |
| **Offline Archive Coverage Audit** | `src/market_predictor/catalyst_model_lab/archive_audit.py` | Canonical `swing_memberships_verified_20190709_20260708_v2.parquet`, `sec_identity_relations.parquet`, `wider_8k_events.parquet` | Audits `15,425` local Market Predictor + read-only TradingFlow events (`0` eligible across executable Arms `A/B/C/D` due to absent historical raw option bid/ask archives). |
| **Historical Cohort Reconciliation (`W2–W3`)** | `src/market_predictor/catalyst_model_lab/historical_cohort.py` | `return_validation.security_transfer_mask`, `canonical.store.file_sha256`, `data/research/swing_backtest_reviewed_action_record_dispositions.json`, `data/research/swing_backtest_reviewed_documented_spin_offs_remaining_request_bound_20261025.json` (fallback `swing_backtest_reviewed_documented_spin_offs.json`), `data/research/swing_initial_fit_sec_form_inventory_corrected_clock/filings.parquet` | Reconciles `3,545` overnight 8-K Item `2.02` candidates across `696` sessions to `3,230` causal `decision_eligible` episodes across `661` sessions, separating `119` verified pre-close releases from `75` untimestamped earlier `report_date` filings and cross-reconciling splits, ordinary/special USD dividends, `1:1` reorganizations, and spin-offs (`O -> ONL`, `BDX -> EMBC`, `DHR -> VLTO`) with read-only TradingFlow `catalog.db`. |
| **Development `Arm A` vs `Arm C` Comparison (`W4`)** | `src/market_predictor/catalyst_model_lab/historical_comparison.py` | `return_validation.{return_folds, date_balanced_weights}`, `return_estimators.{fit_return_regressor, predict_return}` | Pairs causal `09:35 NY` top-5 selection (`0` future-outcome filtering) with dividend-consistent funded daily NAV against buy-and-hold `SPY` and exposure-matched `SPY`, top-5 swap attribution, and `20,000`-resample `20d`/`40d` moving-block percentile bootstrap. |
| **Point-in-Time S&P 500 Roster Manifest (`W5a`)** | `src/market_predictor/catalyst_model_lab/prospective_manifest.py` | `canonical.store.file_sha256`, canonical S&P 500 membership & SEC identity archives | Freezes per-session S&P 500 + permanent SEC CIK roster before `[close - 20m]`, deduplicates dual-class share lines (`497` issuers / `500` lines on `2026-07-08`), validates positive `<= 10`-digit CIKs prior to zero-padding, enforces `verified_at_utc <= freeze_cutoff_utc`, and distinguishes sourced zero-change attestations from dated delta lists. |
| **Broker-Disabled Collector & `20`-Session Replay (`W5b`)** | `src/market_predictor/catalyst_model_lab/prospective_collector.py` | `market_predictor.catalyst_model_lab` schemas & straddle evaluator | Enforces `BROKER_ENABLED = False`, `D3-1`/`D3-2` live-capture gates, per-session manifest binding across contiguous XNYS grids, explicit parsed SEC Item `2.02`, strict OPRA contract metadata agreement across outer/nested/master fields, earnings-only wire release clocks, bounded `[0%, 100%]` confirmed-quote overlap, and `OutcomeBlindnessViolationError`. |

---

## 3. Pinned External & Local Data Inputs

| Input Category | Default Path (Relative to `--root` or `--trading-flow-root`) | Verified Span / Identity |
| --- | --- | --- |
| Point-in-time S&P 500 memberships | `data/canonical/swing_memberships_verified_20190709_20260708_v2.parquet` | `2019-07-09 .. 2026-07-08` (`655` spans) |
| Permanent SEC CIK relations | `data/canonical/sec_identity/sec_identity_20190709_20260708_v2/sec_identity_relations.parquet` | `2019-07-09 .. 2026-07-08` (`635` spans) |
| Wider US 8-K candidate inventory | `data/research/research_lane/wider_us_universe/wider_8k_events.parquet` | `2018-01-02 .. 2024-05-29` (`159,528` rows; filtered to `2019-07-09 .. 2024-05-28` Item `2.02` in cohort funnel) |
| Per-issuer clock-corrected 8-K inventory | `data/research/swing_initial_fit_sec_form_inventory_corrected_clock/filings.parquet` | `2019-07-08 .. 2024-05-28` (`389,876` rows; `10,037` S&P 500 Item `2.02` rows) |
| Issuer earnings event & wire headline inventories | `data/research/issuer_event_family_20190709_20210708_v2/family_events.parquet`, `data/research/issuer_event_family_20210709_20260708_v2/family_events.parquet`, `data/research/swing_initial_fit_issuer_content_inventory/parts/`, `data/raw/alpaca_news_20190709_20210708_v1/`, `data/raw/alpaca_news_20210709_20260708_v1/`, `data/raw/swing_issuer_news_corrections/` | `2019-07-09 .. 2026-07-08` (`9,018` early + `26,370` later issuer event rows; full wire headline chunks) |
| Raw SIP daily stock & benchmark bars | `data/raw/swing_initial_fit_raw_share_daily/_manifest.json` | `2019-07-09 .. 2024-05-28` (`564` units: `551` stock units + `13` benchmark/sector ETFs `SPY`, `QQQ`, `XL*` across `1,231` XNYS sessions) |
| CBOE `VIX` & `VIX3M` daily closes | `data/research/research_lane/cboe_vol_indices/cboe_daily.parquet` | `2014-01-02 .. 2024-05-28` (`2,635` rows) |
| Reviewed corporate-action dispositions & spin-offs | `data/research/swing_backtest_reviewed_action_record_dispositions.json`, `data/research/swing_backtest_reviewed_documented_spin_offs_remaining_request_bound_20261025.json` (fallback `data/research/swing_backtest_reviewed_documented_spin_offs.json`) | `1` refuted `RJF` stock-dividend disposition (`0c3b2854-cfc1-46b1-91c2-cf22aef1a594`); `5` documented spin-off ratios (`BDX -> EMBC`, `O -> ONL`, `DHR -> VLTO`, etc.) |
| External TradingFlow evidence catalog *(read-only, configurable via `--trading-flow-root` or `TRADING_FLOW_ROOT`)* | `../trading_flow/data/research/evidence/catalog.db` & `../trading_flow/data/tradingflow.db` | Datasets `864016f2b8` (corporate actions, `44` partitions / `387,945` raw rows), `64ac6058b5` (spin-off daughter raw SIP daily bars: `EMBC`, `ONL`, `VLTO`), `6720a7d927` (`security_master`, `33,296` USD US-equity symbols), and `tradingflow.db` (`6,361` Finviz calendar rows); opened strictly `?mode=ro&immutable=1` |

---

## 4. Self-Contained `market-predictor-research` Operating Commands

Run the workflows directly from `C:\project\market-predictor`. See the separate instructions for the local four-arm rankings, coverage checks and swap ledger. [Offline four-way comparison](catalyst_model_lab/offline_four_way.md)

```powershell
# 1. Run migrated Catalyst Model Lab regression suite (and existing Market Predictor CLI surface checks)
.venv\Scripts\python.exe -m pytest tests/catalyst_model_lab tests/test_cli_surfaces.py -v

# 2. Verify frozen PLAN.md SHA-256 (must equal f5f10564047690f464aaa87e6d2306c98f4a1de1d47ad2be8b38f7a62044b7d2)
Get-FileHash docs/catalyst_model_lab/PLAN.md -Algorithm SHA256

# 3. Verify the 21 deterministic synthetic straddle/gap/VIX acceptance fixtures (output_sha256 = f0029cdf584dc09b5b5000a6b849d83a3f0c520f6f5d1414ad8bbf91f68ed3fa)
.venv\Scripts\python.exe -B -m market_predictor.research_cli verify-catalyst-lab-fixtures

# 4. Run Milestone 1 strictly read-only archive coverage audit (report_sha256 = 50fab3d6af12ef45621f22a358f76eaf8bc1270ca7f59d0a1eeed2380f9d6eaa)
.venv\Scripts\python.exe -B -m market_predictor.research_cli audit-catalyst-lab-coverage --root . --trading-flow-root ..\trading_flow --output-dir data\reports\catalyst_model_lab\milestone1

# 5. Reproduce historical cohort reconciliation: 3,545 candidates / 696 sessions -> 3,230 causal decision-eligible / 661 sessions, 111 train-fold-imputed 20d warmup rows (report_sha256 = a007409becccf754a5041a12e9320c3d88449ccc3d1da8ca49892c114dedb326)
.venv\Scripts\python.exe -B -m market_predictor.research_cli reconcile-catalyst-lab-historical --root . --trading-flow-root ..\trading_flow --output-dir data\reports\catalyst_model_lab\historical_dev

# 6. Reproduce development Arm A vs Arm C walk-forward & moving-block bootstrap comparison (comparison_report_sha256 = 886c35fc4a4719d7558112efc1391ae99d0cc255c59693cfa16bc120f2c88fbc)
.venv\Scripts\python.exe -B -m market_predictor.research_cli compare-catalyst-lab-historical-vix --root . --trading-flow-root ..\trading_flow --output-dir data\reports\catalyst_model_lab\historical_dev

# 7. Build dated point-in-time S&P 500 + permanent SEC CIK manifest (manifest_sha256 = e8acb23da0a17bc04c19ea9ccd0a7fe49a2d33b6354f4ce6e9399292558c9bc9 on 2026-07-08)
.venv\Scripts\python.exe -B -m market_predictor.research_cli build-catalyst-lab-sp500-manifest --root . --trading-flow-root ..\trading_flow --entry-session-date 2026-07-08 --output data\reports\catalyst_model_lab\sp500_manifest_20260708.json

# 8. Replay an offline 20-session prospective capture bundle (outcomes unread, broker disabled)
.venv\Scripts\python.exe -B -m market_predictor.research_cli replay-catalyst-lab-prospective --root . --trading-flow-root ..\trading_flow --input <bundle.json> --expected-sessions 20 --output-dir data\reports\catalyst_model_lab\prospective_check

# 9. Publish an offline D2 decision for a post-archive session from retained evidence
.venv\Scripts\python.exe -B -m market_predictor.research_cli build-catalyst-lab-sp500-deltas --root . --trading-flow-root ..\trading_flow --entry-session-date 2026-12-02 --delta-output-dir <decision-directory>

# 10. Run a fresh roster-only check on the prior XNYS session before its freeze
.venv\Scripts\python.exe -B -m market_predictor.research_cli check-catalyst-lab-preclose-roster --root . --trading-flow-root ..\trading_flow --entry-session-date 2026-12-03 --output-dir <dedicated-attempt-directory>
```

Use the reported `decision_path` as `--constituent-changes` when building a manifest for one post-archive session. For an offline replay spanning several sessions, pass the decision directory as `--constituent-changes`. The dated decision names one immutable generation and binds its status, delta and manifest hashes. The reader verifies both files and the manifest’s reference to the delta. One writer at a time can evaluate and publish a given session in that decision directory. An overlapping attempt receives a busy error. A blocked retry advances the dated decision without exposing an eligible roster. The reported `delta_path` and any `--verified-roster-dir` export are generation-specific audit files.

The D2 adapter checks the July parent manifest, membership, authority and universe pins, then checks the observation inventory, raw receipts, artifact hashes and change counts. An optional `--timely-proof` index must match the digest and timestamp of already retained evidence. The retained December 1 and December 2 entry-session decisions remain blocked because their covering captures arrived after the roster freeze.

The fresh check uses the retained August parents and collects the public S&P releases, independent roster and SEC identities. Use the New York date of the prior XNYS session. The freeze is 20 minutes before that session's actual close, including early closes. Acquisition, D2 verification and decision publication must finish by the freeze. The command records the last source receipt, acquisition finish, decision check, decision publication finish and command finish as separate UTC timestamps. It uses `SEC_USER_AGENT` from the process environment or the Market Predictor root's `.env`.

Each invocation creates its own attempt and prints the same JSON status it saves to that attempt. Exit code 0 means the D2 reader verified an eligible binding. The status has scope `d2_roster_only`. Eligibility applies to the roster prerequisite, and W6 requires separate authorization. Exit code 2 reports a blocker. Use the decision and observation paths from the current successful result. Retries and overlapping invocations acquire fresh evidence in separate directories. Partial and rejected acquisitions stay under their own attempt's `acquisition` directory. This is a research roster check with no market quote collection or task scheduling.

---

## 5. Pre-`W6` Breadth, Coverage & `80%`-Power Sample-Size Governance Rule

Before reading any prospective post-entry returns (`OutcomeBlindnessViolationError` enforced), the outcome-blind `N = 1` reconciled event check and `20` consecutive XNYS session capture check are evaluated under the following predeclared rule (`src/market_predictor/catalyst_model_lab/w4_power_governance.py`):

1. **Complete Denominator Retention:**
   - Verify `report_sha256` and the canonical feature JSONL digest in `feature_rows_jsonl_sha256`. Reconcile the report's session-manifest digest, counts and event rows against exactly 20 consecutive XNYS sessions. Retain every zero-event session and unconfirmed scheduled event. Reject duplicate event IDs.
2. **Recorded Coverage, Concentration & Choice-Changing Breadth Metrics (*Proposed Pre-`W6` Thresholds for Owner Sign-Off*):**
   - **Timely Release Capture:** `timely_confirmed_overnight_events / independently_verified_overnight_events >= 95%` (aligned with [continuous_catalyst_research_plan_20261130.md](research_briefs/continuous_catalyst_research_plan_20261130.md) §3).
   - **Usable Straddle Ratio:** `confirmed_usable_straddle_events / timely_confirmed_overnight_events >= 70%`.
   - **Issuer & Sector Concentration:** Report Herfindahl-Hirschman Index (`HHI`), effective count `1 / HHI`, max single-issuer share (`<= 25%` proposed), and max single-GICS-sector share (`<= 60%` proposed).
   - **Top-5 Choice-Changing Breadth.** Count distinct permanent issuer CIKs eligible for both arms within each session. Five issuers fill five slots. Six issuers give Arm B at least one alternative. The proposed gate requires two sessions with six or more eligible issuers in the 20-session grid.
3. **Sample-Size & `80%`-Power Rule (`W4`):**
   - **Target Power and Multiplicity.** Size for `80%` power at one-sided familywise `alpha = 0.05` and proposed minimum net lift `+1.50 bps/session`. The default trial has two primary comparisons, `B−A` and `D−C`, with Bonferroni-adjusted `alpha = 0.025` per comparison.
   - **Development Evidence.** Supply the development run reference, registered trial IDs and a SHA-256-bound series of paired daily net basis points for arms A and B. The series must cover at least 80 consecutive XNYS sessions before the prospective grid. W4 uses the standard deviation of empirical 20-session and 40-session moving-block means. Historical `C−A` estimates remain separate development diagnostics.
   - **Sample-Size Method.** A one-sided normal approximation estimates the independent blocks required at each block length. Propose the larger decision-session count across the 20-session primary and 40-session sensitivity checks, plus a 10-session outcome-maturation tail.
   - **W4 sample size remains open.** Historical inputs have no usable raw OPRA straddles for estimating the variance of B minus A. After the roster and feed gates pass and 20 outcome-blind XNYS sessions are captured, review breadth and feasibility before proposing a frozen S&P 500 horizon and ten-session tail. Continue observing the same universe if the evidence is insufficient.
