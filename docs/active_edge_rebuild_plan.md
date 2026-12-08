# Active Edge Rebuild Plan

## Research objective for the swing shortlist

Identify the kind of long-only swing stock the team can follow repeatedly. Use the broad universe for ranking and comparison, then produce a small watchlist with a reason for each name at the decision close. Start with a research cap of five names per 10-session decision. Record the model rank, sector strength against SPY, dated issuer news and SEC filings, and any specific exposure to a world event. Allow an empty list when a rule has no qualifying stocks.

The first candidate is the five highest model scores within the top decile whose sector ETF beat SPY over the preceding 20 trading sessions. Compare it prospectively with the model's unfiltered top five and with same-date sector peers. Record the intended entries before the next open, turnover, costs, drawdown, concentration and sensitivity to the largest winner. Test earnings and regulatory event exposure separately. June–November 2026 is the discovery sample. The standing Step 8 portfolio continues to provide the broad benchmark. [Discovery results](reviews/active_edge_rebuild_handoff.md#stock-niche-discovery)

The paired forward test started with the November 27 close. The May 29 model and both selection rules are frozen. Rank the full recorded cohort and publish both shortlists before entry every ten XNYS sessions. Count a stock as a winner when its return exceeds SPY over the same opens. Report each flag's denominator, wins and mean excess across distinct issuer-decisions, alongside the paired after-cost portfolio results. [Frozen rule](../src/market_predictor/research_lane/shortlist_rule.json) · [Forward handoff](reviews/active_edge_rebuild_handoff.md#five-stock-forward-test)

## 1. Current Active Checkpoint

Current checkpoint: **Step 8 — Standing Daily Prospective `mid_small_beta_neutral_sec_xgb` + `OPRA` Straddle/Skew Accumulation & Maturation Evaluation (`> 2026-11-20`)** (`in progress`).

**November 22 review correction:** the historical completion records below do not
establish current batch/live parity or an untouched prospective test. The existing
[feature audit](reviews/feature_engineering_audit_20260801.md#1-review-of-research-lane-changes-november-22)
records R1–R10, their evidence and required regression checks. Three of the five
retained November 16–20 snapshots were recorded after their intended entry; none
contains SEC-XGBoost scores, and all five have `Unknown` sectors for every scored
stock. Resolve these findings before interpreting forward results as evidence for
the persisted candidate. Preserve original snapshots and historical scoreboards.

### Gemini follow-up for the five open findings

Work on `main` in the canonical checkout. Start with the current working tree, including the uncommitted recorder, evaluator and authority-refresh edits. Keep the saved model, horizons and policy fixed. The implementation at `716f332` and its April replay are the starting evidence. Do the following in order, adding each regression to the existing test module before its fix and recording its failing and passing results.

1. **Enforce admission for each candidate before grading.** In `forward_evaluate.py`, use the audit's `candidate_admissions[candidate_id]` before adding a persisted specification to the rebalance or holdings chain. Missing or rejected admissions must retain their reason and contribute zero holdings, returns, aggregate periods or promotion evidence. Keep explicitly requested retrospective diagnostics in their own pool.
   **Regression** (`tests/test_research_lane_forward_evaluate.py`). Run the evaluator on a timely snapshot with valid holdings and mature prices. Change the model hash and assert the audit reason survives into the report with no portfolio result. On a second run, invalidate only the OPRA candidate specification and assert that its admitted 10-session sibling still earns the expected return.

2. **Count an SEC issuer only after the required submissions parses succeed.** In `forward_record.py`, stage the issuer's rows until both the live-event and batch-feature extractors validate the response. Cache a verified success for the decision cutoff only after both finish. A structurally valid zero-filing response counts. A 404, malformed body, parse failure or old cache entry without proof of success leaves the issuer uncovered. Withhold SEC scores when any required peer is uncovered.
   **Regression** (`tests/test_research_lane_sec_catalyst_model.py` or the recorder tests). Exercise a verified empty issuer beside a peer with a 404, malformed submissions or an exception in the second extractor. Retry at the same cutoff with the cache, including a legacy empty entry. Assert the exact covered and missing IDs, no partial rows or peer ranks, and successful scoring only after the missing peer returns a valid response.

3. **Publish a roster only after every corporate-action page validates.** In `live_cohort.py`, propagate failed or malformed pages and detect incomplete pagination. Require dated identity evidence for the proposed span extensions. Stage the roster and manifest together and expose the completed generation only after validation. A failed refresh must leave the previous verified roster readable.
   **Regression** (`tests/test_research_lane_wider_universe.py`). Start with a verified generation. Return a valid first page with a continuation token, then fail page two. Assert the old manifest, roster hash and coverage date still resolve and the target date is unavailable. Retry with a valid final page containing a rename. Assert the target date is published and both symbol spans meet at the correct effective session. Treat ambiguous identities as unresolved.

4. **Price each holding under its symbol on the actual entry and exit dates.** In `forward_evaluate.py`, keep holdings keyed by stable security ID and use dated identity spans to resolve each price leg before requesting or joining ticker-indexed bars. A later snapshot must never change an earlier price lookup. Report an unresolved leg when the dated mapping is missing or ambiguous.
   **Regression** (`tests/test_research_lane_forward_evaluate.py`). Use provider-shaped bars indexed by ticker, with distinct prices for the old symbol, new symbol and a later issuer reusing the old symbol. Grade an early rebalance alone and again after appending a later one. Assert identical earlier holdings, weights and return. Include a holding that crosses the rename and assert its exact old-symbol entry, new-symbol exit and return. Remove a required span and assert the portfolio is incomplete.

5. **Determine maturity from the XNYS calendar.** In `forward_evaluate.py`, reuse the exchange calendar to assign the decision, entry at `open[t+1]` and exit at `open[t+h+1]`. Align SPY and security prices to those sessions. Compare the expected open with the evaluation cutoff to distinguish a future open (pending) from a past required open with a missing bar (incomplete).
   **Regression** (`tests/test_research_lane_forward_evaluate.py`). Fix the evaluation clock and use a window crossing a weekend and exchange holiday. Assert exact entry and exit dates and returns with complete bars. Drop an intervening SPY session and assert both dates stay fixed. Drop the entry or exit SPY bar while keeping later bars and assert the benchmark comparison is incomplete with the missing date identified. Evaluate before the required open and assert pending.

**Evidence for closing the software milestone.** For each item, add the fix commit, named test, command/result and real-data evidence or remaining limitation to the existing feature audit. Run affected pytest modules, Ruff, strict mypy and `git diff --check`. Exercise the normal record and evaluate commands on retained inputs into a fresh retrospective output. Compare decisions, holdings, session dates, returns and abstentions for the affected candidates. Recheck the five original November snapshots and preserve their bytes. Correct the handoff with the exact artifact paths, candidate IDs, dates and remaining blockers before changing milestone status.

### Original implementation order for R1-R10 (historical)

The following eight items describe the original implementation pass. Use the five follow-up items above for current work.

1. **Audit the starting evidence and enforce the prediction clock (R1).**
   Read the retained manifests, score schemas and exchange calendar. In
   `forward_record.py` and `forward_evaluate.py`, distinguish as-of date, source
   cutoff, actual completed publication time and next tradable open. Admit a
   prediction only if it was published before that open with the required model
   and score. Exercise a weekend, an early close and a late scheduler retry.
   **Pass when** the original five snapshots stay readable, the three recorded
   after entry are identified by date, and zero of the five qualifies for the
   persisted SEC model. Preserve their original bytes.

2. **Bind each candidate to its evidence (R9, foundation for R6).**
   Extend the existing candidate definition with the expected model-manifest
   hash, feature order, cohort, baseline, ranking population, required sources,
   horizon, selection, rebalance and cost rules. Record its identity and payload
   hashes when publishing a snapshot. Verify them on read and on `--skip-existing`.
   Reuse the repository's hashing and atomic publication helpers. **Pass when**
   an identical retry succeeds once, an edited score file is rejected, and a
   different internally valid model cannot be graded under the original identity.

3. **Rebuild the live cohort from decision-date evidence (R2).**
   Use `EvidencePaths` and the roster produced by `wider_universe.py`
   (`roster_spans.parquet`). Apply its issuer identity, effective dates, S&P
   exclusions, price and trailing-liquidity rules before any peer calculation.
   Check that membership actually covers the live date. If coverage ends early,
   report the missing authority and affected date. **Pass when** a retained
   dated cohort matches the batch security IDs and sector assignments, including
   a constituent exclusion, a ticker change and a relocated data-root read.

4. **Use one baseline and one ranking population (R3, R4).** Call the batch
   Stage-1 builder from live scoring with the same 12 price and 12 fundamental
   inputs, history requirements and neutralization. Apply the precise SEC
   transform over the training-defined peer population. Track unqueried issuers
   separately from queried issuers with zero filings. If the source budget or
   available history cannot support that population, report the gap and abstain.
   **Pass when** replaying the same retained session through both entry points
   yields matching IDs, ordered feature values, missingness, baseline, residuals
   and final ranks at both horizons within a declared numerical tolerance.
   Include partial SEC coverage, short beta history and a future-data poison test.
   Feed both paths their source inputs rather than injecting a common baseline.

5. **Define when the OPRA overlay is measurable (R7, R10).** Carry unknown
   benchmark term structure through recording and evaluation. Apply the frozen
   either-index rule only when available observations determine its result.
   Establish timestamps and freshness for option and underlying prices. Where
   only daily VWAP is available, retain it as a labelled diagnostic proxy unless
   the candidate contract explicitly authorizes it. **Pass when** a decisive
   positive ratio, an indeterminate partial response and a total outage each
   produce the expected state, and an intraday underlying move cannot be reported
   as synchronized closing volatility from a daily average.

6. **Freeze holdings before joining outcomes (R5, R8).** Persist selected IDs
   and weights from decision-time inputs. Fix `continuous_rebalance_windows`
   and its consumers so a missing exit on an owned security remains unresolved.
   Keep observed-subset ranking diagnostics separately labelled. **Pass when**
   removing the highest-ranked holding's exit preserves all holdings and weights
   and makes the portfolio return incomplete. Cover a disappearing security,
   a missing price on an unheld security, and a fully observed portfolio. Count
   affected selected holdings and rebalance periods on retained evidence before
   revising the historical return figures.

7. **Grade the policy that was recorded (R6).** Read the snapshot's frozen
   candidate definition. Reuse the batch holdings, rebalance, fill and cost
   functions in the forward evaluator. Distinguish signal labels ending at
   `close[t+h]` from continuous holdings ending at `open[t+h+1]`. If a frozen
   definition lacks a weight or rule, identify that decision before producing
   portfolio economics. **Pass when** the two paths agree on candidate ID,
   horizon, holdings, drift, turnover, costs, portfolio return and matched SPY
   return across consecutive rebalances. Missing required signals must produce
   a recorded reason for abstaining.

8. **Verify both normal entry points and close each finding individually.**
   Add the failing regression beside the affected module before or with each
   fix. Run its focused pytest files, affected Ruff and strict mypy checks, and
   `git diff --check`. Replay retained real inputs into a fresh research output
   using the shared lease and memory policy. Exercise the normal recording and
   evaluation CLIs. Mark replay outputs retrospective. For the first eligible
   new session, verify publication and candidate identity before entry, then show
   pending status until the actual horizon matures. Record missing real evidence
   explicitly if a date, source or outcome is unavailable.

Keep fixes and regression tests together. Prefer sharing the existing transform
or accounting function wherever these steps expose duplicate behavior. Update
the existing feature audit with the commit, test, real artifact and remaining
limitation for each finding. Keep the handoff to the next unfinished action.
Report software verification, first qualifying prediction and first matured
portfolio result as separate milestones.

### Step 8 Milestone Status (November 27)

1. **Software and retrospective replay verified in the working tree.** Items 1-5 are implemented and tested in the working tree. The roster regression verifies that a failed second page or interrupted final publication preserves the previous generation, and that a complete retry applies the rename on its effective date. The November 27 review resolved all 91 disputed spans and the normal refresh rebuilt the November 25 roster. Both SEC parsers verified all 762 peers in the corrected November 25 cohort and all 2,253 selected CIKs at preflight. The November 27 publication subsequently passed its close-time SEC check. Item 4 now resolves both price legs against dated ownership. The November MERC/MERCQ diagnostic ended with a missing SIP exit open. Item 5 anchors both legs to the XNYS calendar and records missing due SPY prices by leg and session. The combined April recorder/evaluator replay reproduced both baseline score and holdings tables, execution dates and returns. The five November manifest hashes and all 15 admission decisions were rechecked. The handoff links the verification report and records the remaining prospective gates.
2. **First qualifying prospective prediction verified November 27.** The recorder published at 18:29:13 UTC with verified close-time SEC submissions for all 762 scored peers. All three candidates passed admission before the November 30 entry. The November 23–25 publications remain excluded. The handoff links the snapshot, per-peer replay and evaluator.
3. **First matured prospective portfolio pending.** The three November 27 candidate portfolios enter at the November 30 XNYS open. Both 10-session portfolios exit December 14 and the 21-session portfolio exits December 30. Record complete holdings, costs and matched SPY returns at the scheduled opens. Missing due prices leave the affected comparison incomplete.

Keep Step 8 in progress until the handoff links passing evidence for all five fixes, the first qualifying prospective prediction and its matured portfolio outcome. April retrospective outputs, legacy November records and a refresh manifest alone cannot satisfy the prospective milestones.

- **Current operational state (November 22):**
  1. The **`mid_small_beta_neutral_sec` Stage-2 `XGBoost` research bundle** (`2019-07-09..2026-07-08`) remains persisted and SHA-256 verified at `data/research/research_lane/models/mid_small_beta_neutral_sec_xgb` (`_manifest.json` SHA-256 `cd18356701f35b44c884d9f587a8e14ed7473878f12f75e2ec27548b4d8ebf04`, `research_only = true`, `actionable = false`).
  2. `MarketPredictorForwardScoringPostClose` remains registered in Windows Task Scheduler (`Monday–Friday` at `22:35` local time via `scripts/install_forward_research_task.ps1` and `scripts/run_forward_research_scoring.ps1`, commit `43e63cd`).

---

## 2. Completed Active Research-Lane Architecture (Steps 5c–7 & Three-Cohort Phases A–D)

### Three-Cohort Research Pipeline — Phases A–D (December 8, `complete`, commits `3f328a4`, `151d2ee`, `8e752f2`, `9e2bb49`)
- **Phase A (`3f328a4`):** Point-in-time US operating common-stock + mid-cap liquidity filter (`midcap_universe_filter.py`, excluding ETFs/commodity trusts, MLPs, foreign private issuers; `$2B` + `$15M` 20d median ADV + `$5` close primary floor and `$5B` sensitivity; Form `15`/`15-12G` termination in `live_cohort.py`), canonical 11 GICS sector classifier preserving `"Unknown"` (`sector_classification.py`, wired into `wider_universe.py`), dated rename rebasing (`catalyst_model_lab/dated_marks.py`), documentary `R8` settlement ledger (`settlement_ledger.py`), and paper execution parity summary (`paper_entry_audit.py`).
- **Phase B (`151d2ee`):** Causal Day-1 intraday confirmation (`intraday_confirmation.py`, 9 ordered features, `0.0` batch/live parity), SEC Form 4 open-market buys / 60d dilution & distress / causal quarterly SUE & revenue/margin surprise (`sec_content_features.py`, 10 ordered features), and multi-label mixed-sentiment news catalyst classifier + binary clinical-biotech risk tagger (`news_catalyst_classifier.py`, 16 categories, 44 snapshot features).
- **Phase C (`8e752f2`):** Purged, embargoed time-block CV + unseen-issuer `GroupKFold` CV (`purged_cv.py`), exact daily-close cash-and-shares funded portfolio engine with Core-SPY + Catalyst Sleeve, tiered costs, `ex-top-1`/`ex-top-3`, and `2x` cost stress (`cohort_portfolio.py`), and sequential real-data three-cohort training (`train_three_cohorts.py`).
  - **Real-data evaluation (`2019-07-09..2024-05-28`, research labels, `data/reports/phase_c_three_cohort_evaluation/summary.md`):** `59,434` 21-session pooled rows (`26,426` `sp500` + `33,008` `midcap_liquid` at `$2B` out of `43,174` non-S&P-500 rows; `$5B` sensitivity `16,088` rows), `126,118` 10-session rows, and `10,049` development overnight earnings episodes (`3,230` S&P 500 + `6,819` mid-cap `8-K Item 2.02`, plus `2,723` post-May-2024 S&P 500 extension rows tracked separately).
  - **Verdict (`0/3` cohorts passed pre-registered gates; all bundles `research_only = true`, `actionable = false`):** `sp500` Purged Time-Block CV rank-lift `NW t = 0.018` (`UI t = 2.047`), `midcap_liquid` `NW t = 0.862` (`UI t = 2.538`), `catalyst_earnings` `NW t = -1.103` (`UI t = 1.630`). Funded Core 70% `SPY` + 30% sleeves trailed `SPY` (`+92.24%`): `midcap_liquid` `+81.45%` (`-10.79 pp`, `18` unresolved delisted exits flagged honestly), `catalyst_earnings` `+76.38%` (`-15.86 pp`). Persisted SHA-256 bundle at `data/research/research_lane/models/three_cohort_v1/manifest.json` (`trials.jsonl` appended).
- **Phase D (`9e2bb49`):** Unified `V1` API cohort routing (`src/market_predictor/research_api/three_cohort_service.py`, `routes.py`, `api.py`: `GET /v1/research/cohorts`, `POST /v1/research/cohorts/predict` with `predictions.read` bearer scope, fail-closed SHA-256 verification, and `actionable = false`) plus immutable pre-entry three-cohort shadow snapshot recorder and pre-paper liquidity/fillability guard (`src/market_predictor/research_lane/three_cohort_shadow.py`).

### Step 7 — Persisted `mid_small_beta_neutral_sec` Stage-2 `XGBoost` Research Bundle & Live `OPRA` Forward Wiring (`complete`, commit `eb600e5`)
- Added `src/market_predictor/research_lane/sec_catalyst_model.py` (`train-research-lane-sec-catalyst-model`) and `tests/test_research_lane_sec_catalyst_model.py` (exact batch/live parity, unqueried `None` missingness, `.ubj`/feature-order `ArtifactIntegrityError` tamper detection, and `OPRA` straddle/skew overlay tests).
- Trained & persisted `data/research/research_lane/models/mid_small_beta_neutral_sec_xgb` (`trials.jsonl` line `15`, `_manifest.json` SHA-256 `cd18356701f35b44c884d9f587a8e14ed7473878f12f75e2ec27548b4d8ebf04`, feature contract SHA-256 `d244cea55bde7b79c22167da6bc83ad315f5165b33fbb3a39826b32d022b868e`, peak RAM `1.92 GiB`, *research labels*):
  - **`10`-session (`10d`) `3`-seed `XGBRegressor` (`xgb_h10_seed0..2.ubj`):** `350` sampled decision sessions (`2019-07-09..2026-06-17`, last matured outcome `2026-07-02` `<= 2026-07-08`), **`260,081` `(stock, session)` examples across `1,525` distinct `mid_small_ex_sp500` securities**; top features `rx_vol_confirmed` (`21.1%`), `rx_material_any` (`13.1%`), `material_abn_vol_20` (`13.1%`), `material_unusual_count_5_60` (`11.3%`), `rx_earnings_202` (`9.7%`).
  - **`21`-session (`21d`) `3`-seed `XGBRegressor` (`xgb_h21_seed0..2.ubj`):** `348` sampled decision sessions (`2019-07-09..2026-06-03`, last matured outcome `2026-07-06`), **`257,820` `(stock, session)` examples across `1,517` securities**; top features `rx_vol_confirmed` (`18.5%`), `rx_material_any` (`15.3%`), `material_abn_vol_20` (`12.4%`), `material_unusual_count_5_60` (`10.2%`), `rx_earnings_202` (`8.6%`).
- Verified live `2026-11-20` end-to-end scoring (`1,000` eligible stocks, `78` SEC-queried stocks across `203` qualified SEC catalyst tuples + `32` boilerplate `8-K`s dropped, `620` `OPRA` option contracts queried, `3` `25d` put-skew falling-knife vetoes, `2` `shock > ATM straddle` breakouts).

### Step 6 — One-Time Unsealed Final-Test Holdout Evaluation (`2024-05-29..2026-07-08`) vs. `SPY` (`complete`, commit `c484658`)
- Added `src/market_predictor/research_lane/sealed_holdout.py` (`evaluate-sealed-holdout-2024-2026`) and `tests/test_research_lane_sealed_holdout.py`, keeping all `<= 2024-05-28` files untouched on disk and writing incremental `2024-05-29..2026-07-08` CBOE, SEC `8-K`/non-`8-K`, and overlap-stitched Alpaca SIP bars to `data/research/research_lane/sealed_holdout_extension_20240529_20260708/`.
- Executed single unsealed evaluation `data/research/research_lane/sealed_holdout_20240529_20260708_20261121T193257Z` (`trials.jsonl` line `14`; `528` holdout sessions `2024-05-29..2026-07-08`, `71` backwardation sessions = `13.45%`, `626` S&P 500 + `1,653` `mid_small_ex_sp500` securities across `2,642` aligned sessions `2016-01-04..2026-07-08`, `0` simultaneous active CIK overlaps, peak RAM `2.13 GiB`, *research labels* on adjusted prices, net of `20 bps` exact post-drift turnover):
  - **Core-Satellite Verdict (`0` specs promoted vs. `SPY`):**
    - `90_10__spy__R1_backwardation_to_spy` (`10d`): `+44.10%` net vs. `SPY +44.21%` (`-0.04%/yr [NW t = -0.05]`, `1/3` positive years; `80/20` `+44.08%`, `-0.02%/yr [NW t = -0.01]`).
    - `90_10__sp500_tilt_news__R1_backwardation_to_spy` (`10d`): `+41.65%` walk-forward refit (`-1.05%/yr [NW t = -0.35]`, **higher Sharpe `1.51` vs. `SPY 1.42`**, **lower MaxDD `-12.52%` vs. `-12.59%`**) and `+40.31%` frozen `2024-05-28` weights (`-1.52%/yr [NW t = -0.50]`) vs. `SPY +44.21%`.
    - `80_20__spy__R2_adaptive_hedge_sec_xgb` (`63d`): `+42.29%` walk-forward refit (`-1.72%/yr [NW t = -1.93]`, `0/3` yrs) and `+42.27%` frozen `2024-05-28` weights (`-1.72%/yr [NW t = -1.96]`) vs. `SPY +46.88%`.
  - **What genuinely held up vs. what failed on `2024-05-29..2026-07-08`:**
    - **Exploratory signal result (qualified by `R8` holding-exit audit):** `mid_small_beta_neutral_sec` Stage-2 SEC residual XGBoost maintained positive Base IC across all 4 horizons (`+0.0142..+0.0259`) plus positive Paired Delta IC across all 4 horizons (**`+0.0005 [NW t = +1.97]` in `3/3` years at `21d`**). On standalone `100% mid_small_ex_sp500` `R1_base_bn_sec_xgb` (`10d`), the previously reported `+44.59%` vs. `SPY +44.21%` relied on legacy last-bar exit fallbacks for `13` of `3,867` selected `(rebalance, holding)` positions across `13` of `52` rebalance periods (`11/1,860` across `10/25` periods at `21d`); under `R8`, multi-year compounded return is incomplete (`portfolio_complete = false`) until documentary corporate-action cash-out prices resolve those missing exits.
    - **Failed out-of-sample:** S&P 500 historical Alpaca news Stage-2 added zero IC (`-0.0004 [NW t = -0.60]` at `10d`); S&P 500 equal-rank active tilt lagged narrow `2025–2026H1` mega-cap returns despite improving Sharpe (`1.51` vs. `1.42`); `R2`'s un-neutralized `raw` mid/small contango leg trailed `SPY` (`+24.99%` vs. `+46.88%` at `63d`); and daily-close `VIX > VIX3M` parking (`R1`) whipsawed `~50 bps` during V-bottom rebounds (`Aug 2024`, `Apr 2025`).

### Step 5h — Live `2026-11-20` Prospective Snapshot & Forward-Outcome Maturation Evaluator (`complete`, commit `1e65122`)
- Added `src/market_predictor/research_lane/forward_evaluate.py` (`evaluate-forward-research-scores`) and `tests/test_research_lane_forward_evaluate.py`.
- Captured Friday `2026-11-20` live snapshot (`data/research/research_lane/forward_records/2026-11-20`: `1,000` SEC-verified `A..Z` common stocks, `647` live catalysts = `284` Finviz Elite + `279` Alpaca `fiscal.ai` + `84` SEC, **`spy_iv_30d = 29.83%` vs. `spy_iv_90d = 25.85%` [`1.1539`]** and **`qqq_iv_30d = 39.59%` vs. `qqq_iv_90d = 31.73%` [`1.2477`]**, `opra_backwardation = true`, `2` falling-knife vetoes, `1` shock `>` straddle).
- Evaluated `9` matured `(snapshot, horizon)` pairs across `2026-11-16..2026-11-19` through `2026-11-20` (`data/research/research_lane/forward_evaluations/forward_eval_20261121T185348Z`, *research labels*, zero sealed data read):
  - **`OPRA` `falling_knife_put_skew_veto` (`25d` Put–Call IV Skew):** vetoed falling-knife stocks trailed `SPY` by **`-1.66%` (`3d` from `2026-11-16`)** and **`-6.02%` (`3d` from `2026-11-17`, `-11.96%` absolute drop vs. `-5.94%` `SPY`)**.
  - **`OPRA` `catalyst_shock_to_straddle > 1.0`:** the `3` `2026-11-17` stocks whose catalyst shock exceeded `ATM Straddle %` **beat `SPY` at all 3 matured horizons (`1d +1.77%`, `2d +0.22%`, `3d +0.31%`)** during the `-5.94%` market sell-off.
  - **`R1` backwardation shift (`2026-11-16`):** live `OPRA` backwardation (`1.0330 > 1.0`) shifted the `10%` satellite into `SPY` (`+0.00%` vs. `SPY`, avoiding `-1.07%` unhedged `beta_neutral` / `-9.21%` unhedged reversal drawdown).

### Step 5g — Frozen Prospective Candidate Registry & Idempotent `"latest"` Daily Recorder (`complete`, commit `8eae9ca`)
- Added `FROZEN_PROSPECTIVE_CANDIDATES`, `resolve_latest_completed_session` (`16:20 ET` post-close `SPY` `1Day` SIP bar check strictly `> 2026-07-08`), and `--as-of-date latest --skip-existing` fast-path idempotency in `src/market_predictor/research_lane/forward_record.py` and `src/market_predictor/commands/research_lane.py`.
- Retained immutable forward snapshots in `data/research/research_lane/forward_records/`: `2026-11-16`, `2026-11-17`, `2026-11-18`, `2026-11-19` (`forward_log.jsonl` `4` lines).

### Step 5f — Zero-Fit Live Alpaca `OPRA` Option-Chain Overlay (`complete`, commit `934b6e3`)
- Added `src/market_predictor/research_lane/opra_options.py` and `tests/test_research_lane_opra_options.py`: right-anchored OCC option parser, safeguarded Newton-Raphson + bisection Black-Scholes IV/delta solver, 3-window `/v2/options/contracts` selection (`[2..20d]` front ATM, `[21..55d]` 1M ATM + `25d` put/call delta wings, `[72..125d]` 3M ATM), variance-interpolated `SPY`/`QQQ` `30d/90d` IV term structure, front-expiry `ATM Straddle %` + `catalyst_shock_to_straddle`, `25d` Put–Call IV Skew + `falling_knife_put_skew_veto`, and `score_r2_opra_conditioned`.
- Real `2026-11-16` prospective run (`data/research/research_lane/forward_records/2026-11-16`): `1,000` SEC-verified `A..Z` US common stocks (`>= $5`), `384` live catalysts (`188` Finviz Elite + `124` Alpaca `fiscal.ai` + `72` SEC), **`spy_iv_30d = 18.25%` vs. `spy_iv_90d = 17.67%` (`1.0330`)**, **`qqq_iv_30d = 28.84%` vs. `qqq_iv_90d = 26.33%` (`1.0955`)**, `opra_backwardation = true`, `1` falling-knife reversal veto (`2026-11-17` recorded `22` straddles, `12` `25d` skews, `2` falling-knife vetoes, `3` catalyst shocks `> 1.0x` straddle).
- Provider fact recorded via bounded probe (`0` sealed rows read): `/v1beta1/options/bars` begins `2024-01-18` / `2024-02-01` (`82` sessions before `2024-05-28`), preventing pre-holdout tree fitting without unsealing `2024-05-29..2026-07-08`.

### Step 5e — Public CBOE Volatility Term-Structure & Skew Regime Conditioning (`complete`, commit `cfa52f8`)
- Added `src/market_predictor/research_lane/vol_regime.py`; retained `data/research/research_lane/cboe_vol_indices/cboe_daily.parquet` (`2,635` rows `2014-01-02..2024-05-28` across `VIX`, `VIX3M`, `VIX9D`, `VXN`, `SKEW`; `313/2,114` backwardation sessions = `14.81%`; `trials.jsonl` line `13`).
- Measured results (*research labels* on adjusted prices, net of `20 bps` post-drift turnover):
  - Zero-fit **`R2_adaptive_hedge_sec_xgb`** beat `SPY` standalone across all `4` horizons (`OOS 2021..2024`), compounding **`+98.03%` vs. `+72.68%` for `SPY` at `63d`** (`+9.70%/yr [NW t = +1.77]` vs. matched mid/small; joint `80/20` compounded **`+79.81%` vs. `+72.68%`** `[NW t = 0.95]`).
  - Zero-fit **`R1_backwardation_to_spy`** compounded **`+162.51%` vs. `+130.57%` for `SPY`** on `OOS 2020..2024` (`10d`, `90/10`, `+2.74%/yr [NW t = 0.93]`, `4/6` positive years, **MaxDD `-22.92%` vs. `-24.15%` for `SPY`**).
  - Fitted **`R3_vol_interaction_xgb`** collapsed out-of-sample (`-1.66%..+19.79%` standalone) and its code was retired per `AGENTS.md` §3.2.

### Step 5d — Unified Core `SPY` / S&P 500 Tilt + Mid/Small SEC-Catalyst Satellite & Multi-Source Live Catalysts (`complete`, commit `e247eda`)
- Added `src/market_predictor/research_lane/core_satellite.py`, `FINVIZ_API_KEY` alias support in `src/market_predictor/config.py`, and Finviz Elite (`news_export.ashx`) + Alpaca (`fiscal.ai`) + SEC live catalyst capture in `forward_record.py` (`trials.jsonl` line `12`, `585` S&P 500 + `1,559` `mid_small_ex_sp500` securities, `0` active CIK overlaps).

### Step 5c — Beta/Vol/Sector-Neutralized `mid_small_ex_sp500` & `$0` Precise SEC Catalysts (`complete`, commit `643c801`)
- Added `src/market_predictor/research_lane/beta_neutral.py`; collected `data/research/research_lane/wider_us_universe/wider_non8k_catalysts.parquet` (`208,322` `SC 13D/A`, `S-1/S-3/424B`, and `NT 10-K/Q` filings `<= 2024-05-28` across `2,253` CIKs) and retained `data/research/research_lane/wider_beta_neutral_mid_small_ex_sp500_20261119T222600Z` (`trials.jsonl` line `11`).
- **Stage-2 precise SEC catalysts passed §5.6's paired `NW t >= 2.0` gate in `4` specs** (`equal_rank_24 + news_xgboost` **`+0.0005 [NW t = +3.05]` in `5/5` OOS years at `5d`** and **`+0.0007 [NW t = +2.76]` in `4/5` OOS years at `63d`**), and `[sector, beta_252d, idio_vol_60d]` orthogonalization lifted `21d` buffered skill from `-0.77%/yr` to `+1.01%/yr` (`+3.03%/yr` at `63d`).

---

## 3. Consolidated Negative-Evidence & Superseded Trial Ledger (`trials.jsonl` Lines 1–13)

Superseded intermediate scoreboard folders, `127` unreferenced failed/intermediate `data/research` work folders (`7.66 GB`), `docs/contracts/tradingflow_handoff.md`, `R3_vol_interaction_xgb`, and failed standalone scorer CLI commands (`score-price-predictors`, `score-fundamental-predictors`, `score-short-reversal`, `score-benchmark-tilt`, `score-core-satellite-spy`, `score-vol-regime-core-satellite`, `score-swing-setups`, `score-technical-models`, `score-two-stage-models`, `score-wider-two-stage-models`) were retired per `AGENTS.md` §3.2 and §3.8. Full commit, input-hash, and metric provenance remains in `data/research/research_lane/trials.jsonl`:

| Trial(s) | Step & Scope | Key Measured Result (*research labels*, `<= 2024-05-28`) | Disposition |
|---|---|---|---|
| Line `1` | Step 1: `12` price predictors on S&P 500 (`585` securities) | Weak standalone S&P 500 ordering (`composite_all` `21d` IC near `0`). | Inputs retained in `predictors.py`; `score-price-predictors` & folder retired. |
| Line `2` | Step 2a: `12` SEC `company_facts` + `8-K` Item `2.02` inputs | Fundamental inputs verified point-in-time; standalone S&P 500 spread weak after `20 bps`. | Inputs retained in `fundamentals.py`; `score-fundamental-predictors` & folder retired. |
| Line `3` | Step 2b: `~50` technical indicators + `24` Ridge/XGBoost specs | Median OOS IC `< 0.03` across `24` specs; rule not met. | `indicators.py` & `fitted.py` retained; `score-technical-models` retired. |
| Line `4` | Step 2c: `1–3` session short-term reversal | Passed development reading rule at **`3` sessions only**; negative when cap-weighted (`-2.43%/yr [t = -2.21]`). | Math retained in `reversal.py`; `score-short-reversal` & folder retired. |
| Lines `5–6` | Steps 3a & 3b: `Setup A/B/C` candle breakouts + `+2.5/-1.0 ATR` & `MTR(14)` + Stage-2 `XGBClassifier` | `58.8%` stop-out / `22.4%` timeout rate; all Stage-1 & Stage-2 specs trailed matched `SPY` (`-0.25%..-0.34%/trade`, `t = -1.61..-3.57`); `MTR(14)` raised stop-outs to `63.0%`. | Dead-end modules (`setups.py`, `barrier_labels.py`, `meta_model.py`) deleted. |
| Line `7` | Step 4: S&P 500 cap-weighted benchmark tilt & rank hysteresis (`buy top 10% / hold top 33%`) | Hysteresis cut turnover `71.8% -> 31.3%` (`+6.10%/yr [t = 1.94]` skill at `3d`), `0/48` product specs hit `NW t >= 2.50` vs. `SPY`. | Hysteresis & tilt engine retained in `benchmark_tilt.py`; `score-benchmark-tilt` & folder retired. |
| Line `8` | Step 5a: Extended `2016–2024` S&P 500 two-stage (`556` CIKs in `sp500_free_backfill`) | Stage-1 `21d` IC `-0.0005 [t = -0.03]`; Stage-2 Alpaca news failed on `2024–2026` holdout (`-0.0004 [t = -0.60]`). | `sp500_free_backfill` & `two_stage.py` retained; `score-two-stage-models` retired. |
| Lines `9–10`, `12–13` | Steps 5b/5d/5e: Wider universe + pre-holdout Core-Satellite grids | Superseded by Step 6 `2024–2026` holdout (`sealed_holdout_20240529_20260708_20261121T193257Z`) and Step 5c `wider_beta_neutral_mid_small_ex_sp500_20261119T222600Z`. | `wider_us_universe` retained; intermediate scoreboards & `score-core-satellite-spy` / `score-vol-regime-core-satellite` retired. |

---

## 4. Historical Governed Swing, Investment & Storage Summary (Closed / Deferred)

The following pre-research-lane workstreams remain historical or user-deferred evidence; their hash-bound contracts (`docs/strategy_execution_ledger.json`, `docs/strategy_hypothesis_registry.json`, `docs/reference_model_inventory.json`, `docs/model_artifact_retention_inventory.json`, `docs/evidence/*`, `docs/model_cards/*`) are preserved intact:
- **Configurable `--data-root` Storage Infrastructure (November 13, commit `d3211ee`):** `EvidencePaths` implemented and verified; physical `C:`-to-`D:` dataset copy remains paused by user instruction (`all C: originals intact`).
- **Investment Cohort `63d/252d` Evaluation (November 6–11, `docs/research_briefs/benchmark_outperformance_recommendations_20261115.md section 11`):** SEC `company_facts` ratios, ICTax benchmark distributions, and `3,177` known / `715` unresolved holding outcomes audited; no investment model promoted or served.
- **Governed Swing Technical & Relationship Return Fits (September–October, `docs/reviews/feature_engineering_audit_20260801.md`):** `314,167`-row technical and relationship fits completed (`mean IC 0.0007..0.0147`, MSE worse than zero-excess baseline); intraday prediction retired (`KS4` / `KS6` historical records only); communicating APIs remain `V1` with `actionable = false`.
