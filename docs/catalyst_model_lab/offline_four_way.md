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
