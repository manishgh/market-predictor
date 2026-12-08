# Offline four-way catalyst ranking comparison

Arm A uses the seven market features frozen in the historical development comparison. Arm B adds the pre-release straddle-implied move and signed gap divided by that move. Arm C adds signed gap multiplied by the prior VIX/VIX3M ratio. Arm D adds both feature groups.

Start with every decision-eligible overnight earnings episode in the point-in-time S&P 500 for the frozen development period. Candidate inclusion is determined before looking at quotes, fills or outcomes. For each comparison, a date can enter training or ranking only when every eligible episode on that date has the required features. B minus A tests options; C minus A tests VIX; D minus C tests options with VIX already present. The complete dates may differ across comparisons. The report counts incomplete dates separately from dates with no eligible events.

Each arm uses the historical fixed Ridge and shallow boosted regression settings, equal total label weight per training session, training-only median imputation with missingness indicators, and four expanding folds on the full XNYS decision calendar. The initial training span is 503 exchange sessions. Each fold places ten exchange sessions between training and scoring and uses only labels observed strictly before the first score date's decision. A fold needs variable labels from at least two training sessions to generate scores. The covered cohorts share the same calendar boundaries.

Before fitting, the first lexical ticker and episode represent each issuer in each session and covered cohort. At the open-plus-five-minute decision, each fitted arm ranks those candidates and selects up to five positive scores. Ties resolve by issuer, ticker and episode. An entry must occur strictly after the decision and by open plus ten minutes. The scheduled exit is the close ten exchange sessions after entry. The ranking is fixed before scoring the selected names' outcomes. A missed entry leaves its slot in cash.

## Reproduce the synthetic run

```powershell
.venv\Scripts\python.exe -B tests\support\catalyst_four_way_fixture.py data\reports\catalyst_model_lab\four_way_fixture
.venv\Scripts\python.exe -B -m market_predictor.research_cli compare-catalyst-lab-four-way --input data\reports\catalyst_model_lab\four_way_fixture\manifest.json --output-dir data\reports\catalyst_model_lab\four_way_fixture_result
```

The fixture exercises the complete path with generated inputs and outcomes. Choose a new output directory for each invocation. The command stages all report files together before publishing that directory.

## Use retained evidence

The input manifest schema is `catalyst_model_lab.four_way_input.v1`. Every file reference contains `path` and the lowercase SHA-256 of its exact bytes. Relative paths resolve from the manifest directory. The session bounds are inclusive XNYS dates.

- `reconciled_historical` uses the pinned `historical_episodes.jsonl` as `data` and the associated `cohort_reconciliation_report.json` as `reconciliation_report`. Set `start_session` to `2019-07-09` and `end_session` to `2024-05-28`. Find the file digests with `Get-FileHash -Algorithm SHA256`. These inputs supply historical VIX diagnostics and daily-open-to-close 20-bps excess-return labels. The historical run reports `COVERAGE_ONLY` for the options question when OPRA evidence is absent.
- `archived_replay` uses the candidate JSONL as `data` and the native Catalyst Lab feature-build input as `native_feature_bundle`. Supply `observed_until` as an aware ISO timestamp and optionally `slot_capital` in dollars, defaulting to 10,000. Each candidate supplies `episode_id` matching the native `event_id`, `issuer_id`, `ticker`, `entry_session_date`, `decision_at`, `baseline_available_at`, the seven baseline fields and the observed `outcome` object. For a filled outcome, supply `state`, `available_at`, `entry_at`, `exit_at`, `entry_ask`, `exit_bid`, `entry_displayed_shares`, `exit_displayed_shares`, `shares`, `entry_fee` and `exit_fee`. Supply `spy_entry_at`, `spy_exit_at` and `spy_return` to form the training label, after-cost stock return minus matched-interval SPY return. [Archived replay example](../../tests/catalyst_model_lab/test_four_way_inputs_and_swaps.py)
  Also supply a hash-bound `session_coverage` JSON file with `{"decision_sessions":[{"entry_session_date":"YYYY-MM-DD","state":"complete"}]}`. Include exactly one record for each XNYS date in order, even when no eligible events occurred. The report identifies these as supplied capture attestations. Missing or incomplete dates fail input validation. The three trailing 20-day fields can be null during warmup; the signed, absolute and relative gaps must be finite.
- `synthetic_fixture` uses generated data and is identified as synthetic in the report.

For archived historical replay, pass the independently reconciled manifest as `--universe`. The loader checks its episode digest against the frozen study. The native feature validator rebuilds the gap, option and VIX values and checks candidate identity and clocks. Missing records stay in the universe ledger; a partly observed date cannot produce a top five. Fills and SPY returns still require independent archive evidence. For an inventory before quotes arrive, use the historical manifest itself as `--input`.

```powershell
.venv\Scripts\python.exe -B -m market_predictor.research_cli compare-catalyst-lab-four-way --input <archived-quotes-manifest.json> --universe <historical-manifest.json> --output-dir <new-result-directory>
```

## Read the result

`universe_candidates.jsonl` lists the issuer, ticker, episode, session, candidate record presence and feature coverage for the full eligible universe. The `universe_coverage` section counts every XNYS date and distinguishes dates with six or more competing issuers. A zero denominator on a date means no eligible event. A positive denominator and zero quotes means evidence is missing. For ranked arms, `selected_pick_outcomes` gives the selected count, the count with filled and SPY-matched outcomes, and the equally weighted mean after-cost stock return minus SPY among those matched fills. A missing matched outcome stays out of that mean and remains visible in the selected count.

- `four_way_report.json` records file hashes, outcome basis, coverage, label-purge and fold counts. Each cohort and learner includes paired rank correlations on the same mature issuer episodes and swap summaries with observed and unresolved denominators. A missing options result is explicit. The VIX cohort can still contain diagnostic rankings.
- `four_way_oof_rankings.jsonl` contains each scored issuer episode, score, rank and selection for each arm, cohort and learner.
- `four_way_membership_swaps.jsonl` contains each entered/displaced pair with its session, fold, cohort, learner and contrast. Each stock includes both ranks, fill state, recorded execution clocks and after-cost contribution when observed. A null side represents a cash slot.

Swap contributions use actual earned dollar P&L divided by the capital of five fixed slots. The report separates membership-change contribution from the complete five-slot basket difference. Confirmed no-fills earn zero in their slots. Pending, partial and unknown outcomes remain unresolved. The baskets are independent by decision date, so their returns do not represent compounded NAV. The historical run uses daily-bar research labels and records executable performance as unavailable.

## Check matched stock results

```powershell
.venv\Scripts\python.exe -B -m market_predictor.catalyst_model_lab.stock_monitor --comparison-dir <result-directory>
```

The check verifies the report and its three ledgers before reading them. It reports
options coverage, selected-pick fill states, and after-cost stock returns over each
pick's matched SPY interval. The paired session measure averages those pick returns
within each arm on the same decision dates. A pending pick, incomplete fill, or
missing benchmark interval keeps its date out of that comparison. Confirmed no-fills
appear in the pick counts and have no matched stock interval. Options additions and
displacements retain the four-way report's fixed-capital stock-only swap accounting.

Run the check against a new verified comparison when additional archived outcomes
are available. The comparison ranks at 09:35 New York time using option features
captured before the release. Its walk-forward fits are development evidence.
Prospective tracking requires frozen paired models, time-stamped forward selections
and the subsequent matching stock and SPY outcomes.

Once approved forward evidence is available, add it to the same check.

```powershell
.venv\Scripts\python.exe -B -m market_predictor.catalyst_model_lab.stock_monitor --comparison-dir <result-directory> --forward-manifest <manifest.json> --forward-manifest-sha256 <approved-digest>
```

Supply the manifest digest from an independently trusted publisher. The evaluator
checks the exact bytes, exchange-calendar timing, point-in-time roster and quote
coverage. The publisher attests that the census includes all decision-eligible
releases and that the publication timestamps are authentic. Every file reference uses
`{"path":"file.json","sha256":"<lowercase SHA-256>"}`, relative to the manifest.

- The manifest uses `schema_version` = `catalyst_model_lab.stock_forward.v1`.
  It supplies `approval`, `observed_until`, `first_session`, `last_session` and
  an ordered `sessions` list with one `entry_session_date` for every XNYS date
  in that range. Each row may reference `rankings`, its independent `universe`
  census and independently updated `outcomes`. A session missing rankings stays visible.
- The approval contains `frozen_at`, `without_options`, `with_options`,
  `slot_capital` and `models` with file references by arm. The accepted pairs
  are A/B and C/D. The freeze must precede the decision.
- The rankings contain `entry_session_date`, `decision_at`, `published_at`,
  `approval_sha256`, `universe_sha256`, `native_feature_bundle` and `arms`. Both
  arms supply every eligible issuer's representative with `episode_id`,
  `issuer_id`, `ticker` and `score`. Publication must occur during the
  09:35 New York minute and precede every fill. The universe contains
  `entry_session_date`, `observed_at`, `coverage` = `complete` and an
  `eligible_episodes` list with those three identity fields for each episode.
  It also references `membership`, the native W5a point-in-time roster for that date.
  The evaluator rebuilds the native feature bundle with the same quote and
  receipt checks as the archived replay.
- The outcomes document supplies `rankings_sha256` and an `outcomes` list
  with `episode_id`, the archived replay stock `outcome` and a separate
  `spy_outcome` in the same execution format. For a filled SPY leg, include
  the executable entry ask, exit bid, clocks, quantities, displayed size and
  both fees. Adjusted shares or holding cash require reconciled corporate-action
  evidence. Scalar SPY returns leave the benchmark incomplete. A later snapshot
  can add outcomes while retaining the same ranking bytes. Missing evidence is
  pending before the scheduled exit and incomplete once due.

The SPY sleeve matches each stock's execution interval and initial deployed cost.
Empty slots, unspent slot cash and confirmed no-fills earn zero in both sleeves.
Stock and SPY portfolio values use five fixed slots. The paired mean gives each
matured decision date equal weight, including dates on which both arms held cash.
The evaluator reads retained evidence locally.

For derived capture, reference the collector's published `coverage.json`
as `derived_capture` in the session and bind its digest in the rankings as
`derived_capture_sha256`. The ranking's native feature bundle then carries
the 09:35 as-of earnings events, SIP open and prior close, corporate actions when
applicable, and prior VIX evidence for C/D. Omit closing option quotes and spot
observations from that bundle. Earnings events require a confirmed SEC Item 2.02
revision with its prospective receipt clock.

The evaluator checks the closing receipt's integrity, roster binding, per-episode
coverage and synchronized option and spot clocks. It recomputes the signed open
gap divided by the recorded implied move. Derived receipts retain the collector's
qualification and implied move. Raw prices, sizes and contract observations are
available for independent replay only with the raw evidence path. Both paths
require an independently pinned publisher and matching stock and SPY outcomes
for forward economics.

## Historical stock-option and earnings results

The December 6 historical study queried 3,230 eligible overnight earnings releases across 661 sessions in the point-in-time S&P 500. A free public daily-chain archive yielded 1,678 usable nearest-strike call/put pairs. Each source date precedes the New York release date. The study matched both contracts to the same expiry and strike and used the as-traded SIP share price on the corresponding session. The source supplies a date label. The original observation time, publication time and contract deliverables remain unverified. These results therefore apply to the lagged daily proxy. [Event and session coverage](../../data/reports/options_acquisition_20261206/free_dolthub_historical_earnings/coverage_summary.json)

The gap models trained through 2021, selected their regularization strength on 2022 and evaluated later historical releases. Among 587 covered test events, adding the straddle fraction to trailing price features reduced mean absolute error in overnight gap size from 2.87 to 2.61 percentage points. The estimated reduction was 0.18–0.34 points using a 95% block interval over event dates. Adding prior issuer earnings gaps to both models reduced the incremental improvement to 0.13 points. For gap direction, price-only AUC was 0.528 and price plus options AUC was 0.504. [Gap model results](../../data/reports/options_acquisition_20261206/historical_earnings_gap.json)

The stock-ranking study ranked at 09:35 New York and compared same-day closing marks with the closes ten XNYS sessions later. Both stock and SPY legs incurred 10 basis points per side. Of 76 test dates with at least five eligible issuers, three had usable options for every issuer. Two had exactly five eligible issuers. On January 25, 2023, the only fully covered date with a choice for the fifth slot, adding options moved FFIV in and MSFT out. Their respective returns through February 8 were −0.33% and +10.63%, versus +2.37% for SPY. The equal-weight basket lost 2.19 percentage points from the swap, both with and without VIX. Three-date mean basket returns were −1.07% with options, −0.33% without and +0.24% for SPY. One changed portfolio is insufficient to evaluate a repeatable stock-selection advantage. [Basket membership, measured returns and costs](../../data/reports/options_acquisition_20261206/historical_earnings_top_five.json)

After reviewing the primary result, we extended the expiry limit from 14 to 35 days for missing pairs and kept all original observations. This sensitivity covers 2,460 of 3,230 events and 19 of the 76 test dates with at least five eligible issuers. Fifteen fully covered dates had at least six candidates. We refit all four arms on matching covered data. Each table entry is a mean net ten-session basket return; the 19 baskets can overlap. [Coverage and expiry mix](../../data/reports/options_acquisition_20261206/free_dolthub_historical_earnings_35d/coverage_summary_35d.json)

| Historical stock ranking | Without stock options | With stock options | Matched SPY | Dates where a swap helped |
|---|---:|---:|---:|---:|
| Market features | +1.74% | +1.57% | +1.23% | 2 of 9 changed |
| Market features and VIX | +1.52% | +1.54% | +1.23% | 4 of 10 changed |

Without VIX, SYK replacing EQR added 1.34 percentage points to the January 31, 2024 basket. NFLX replacing CCI cost 1.57 points on October 19, 2023. On 850 covered test events the wider expiry rule also reduced mean absolute gap-size error, from 2.61 to 2.47 percentage points. The resulting direction accuracy was 49.8%. Expanding coverage changes the training sample and the expiry exposure, and the same historical test dates were reused. [All swaps and returns](../../data/reports/options_acquisition_20261206/historical_earnings_top_five_35d.json) · [850-event gap analysis](../../data/reports/options_acquisition_20261206/historical_earnings_gap_35d.json)

### Historical position sizing with frozen picks

The December 7 replay kept the saved five stocks in each basket and weighted each by the reciprocal of its pre-release implied move, normalized to invest the basket in full. Stock exposure began at the post-release close and ended ten XNYS closes later. Ten initially equal portions of capital rotated by session, with idle cash earning zero and 10 basis points charged per side. Matching the same funding and costs lets the weights account for the difference between the two stock portfolios.

On the 19 fully covered dates in the 35-day expiry study, the baseline stock ranking returned +2.97% with implied-move sizing and +3.31% with equal sizing. Daily close-to-close maximum drawdowns were −1.49% and −1.57%, respectively. SPY on the same event schedule returned +2.34% with a −1.48% drawdown. Continuously holding SPY over the same period returned +32.22% with a −9.97% drawdown. The event portfolios averaged about 5.9% invested. An independent cash-and-shares calculation reproduced every daily value for all four rankings and the two SPY benchmarks under both expiry limits. [Sizing report](../../data/reports/earnings_position_sizing_20261207/report.json) · [Daily NAV](../../data/reports/earnings_position_sizing_20261207/daily_nav_35d.csv) · [Stock weights and returns](../../data/reports/earnings_position_sizing_20261207/weights_35d.csv)
### Calendar-year 2022 and the separate November 2026 refit

The 2022 replay fitted the baseline stock ranker on 2019–2020 earnings, tuned its ridge penalty on 2021 outcomes and froze it after refitting on 1,144 observations whose ten-session returns were known by December 31, 2021. Of 136 earnings dates in 2022, 50 had five or more eligible issuers. Four had a usable lagged call/put pair for every candidate under the 35-day expiry rule. Options coverage determined which dates qualified. The seven market features determined the rankings.

| 2022 portfolio | Net return | Maximum daily-close drawdown |
|---|---:|---:|
| Equal-weight five, idle cash | +0.77% | −0.88% |
| Equal-weight five, idle SPY | −17.91% | −24.44% |
| SPY buy and hold | −18.34% | −24.50% |

Each basket occupied one of ten rotating portions of capital for ten sessions. All stock and SPY trades incurred 10 basis points per side. The idle-cash portfolio held stocks on about 1.6% of available sleeve-days. The share ledger independently reproduced all three daily portfolio values from the December 31, 2021 starting close through the December 30, 2022 ending close. [Results and sample counts](../../data/reports/earnings_2022_and_refit_20261207/final_results.json) · [Picks](../../data/reports/earnings_2022_and_refit_20261207/picks_2022.csv) · [Daily NAV](../../data/reports/earnings_2022_and_refit_20261207/daily_nav_2022.csv)

A separate model used 2,651 matured observations to train through 2025 and 910 entries in 2026 to tune. The final fit used 3,573 observations including 12 whose holding periods crossed the training/validation boundary. The last included entry was November 13, 2026 and its exit was November 30. The 2026 observations are development data for this model. [Training and coverage audit](../../data/reports/earnings_2022_and_refit_20261207/training_through_november.json) · [Fitted model](../../data/reports/earnings_2022_and_refit_20261207/through_november_2026.joblib)
### 2022 stock-only replay on all 50 eligible dates

The frozen pre-2022 baseline also ran on every 2022 date with at least five eligible earnings issuers, using stock and benchmark features to score candidates regardless of options coverage. The 50 equal-weight baskets held 136 distinct issuers across 250 selections. Picks and scores matched the earlier run on its four overlapping dates. At the same ten-session holding period, capital allocation and 10 basis points per side, idle cash returned +4.36% with a −7.33% maximum daily-close drawdown. Idle SPY returned −15.51% with a −21.62% drawdown. SPY buy and hold returned −18.34% with a −24.50% drawdown. A separate share ledger reconciled every daily portfolio value. [All-date report](../../data/reports/earnings_2022_and_refit_20261207/all_50_dates/report.json) · [Stock picks](../../data/reports/earnings_2022_and_refit_20261207/all_50_dates/picks_2022.csv) · [Daily NAV](../../data/reports/earnings_2022_and_refit_20261207/all_50_dates/daily_nav_2022.csv)
