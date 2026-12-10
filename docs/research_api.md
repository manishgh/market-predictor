# Research & Three-Cohort API V1

All research endpoints are mounted under the canonical `/v1/` FastAPI service (`src/market_predictor/api.py`) and require Bearer authentication with the `predictions.read` scope. Every research response is strictly non-actionable (`research_only: true`, `actionable: false`) and never grants broker trading authority.

Start the server using `configs/runs/api_server.toml` settings (see [README.md](../README.md)):

```powershell
$env:API_ENVIRONMENT = "development"
$env:API_AUTH_MODE = "development"
$env:API_DEVELOPMENT_BEARER_TOKEN = "replace-with-a-private-token-at-least-32-chars"
.venv\Scripts\uvicorn.exe market_predictor.api:create_app --factory --host 127.0.0.1 --port 8000
```

In development mode, open `/docs` (Swagger UI) or `/openapi.json`. In `entra` production mode, interactive docs are disabled and JWT verification uses the configured issuer, audience, and local JWKS.

---

## Three-Cohort & Two-Signal Endpoints (Active Research Surface)

These routes serve SHA-256-verified outputs from `data/research/research_lane/models/three_cohort_v1` across the three active equity cohorts: `sp500`, `midcap_liquid`, and `catalyst_earnings`.

### `GET /v1/research/cohorts`

Lists all three cohorts, their bundle SHA-256 digests, model names, horizons, saved out-of-sample session date ranges, pre-registered acceptance flags, and explicit `actionable: false` governance status.

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/research/cohorts" `
  -Headers @{ Authorization = "Bearer $env:API_DEVELOPMENT_BEARER_TOKEN" }
```

### `POST /v1/research/cohorts/predict`

Returns ranked out-of-sample cohort candidates for an exact saved `session_date`, exposing **separate** `technical_signal` (Signal 1: momentum/trend rank) and `catalyst_news_signal` (Signal 2: SEC filings, direct-issuer news, `-7%` high-volume shock, `VIX > VIX3M` panic, and binary clinical-biotech flags) alongside `combined_signal_action`.

**Request (`extra="forbid"`):**

```json
{
  "cohort": "sp500",
  "session_date": "2024-05-28",
  "top_k": 5,
  "exclude_binary_biotech": true
}
```

- `cohort`: `"sp500"`, `"midcap_liquid"`, or `"catalyst_earnings"`.
- `session_date`: exact ISO `YYYY-MM-DD` date present in the verified bundle (no silent substitution of nearby dates).
- `top_k`: integer `1..100` (default `15`).
- `exclude_binary_biotech`: boolean (default `true`; filters SIC `2834`/`2836` clinical-trial biotech names).
- `tickers`: optional list of up to `100` canonical US symbols to filter the returned cross-section.

**Key Response Fields (`200 OK`):**

| Field | Type | Meaning |
|---|---|---|
| `research_only` / `actionable` | `bool` | Always `true` / `false` in research mode |
| `bundle_manifest_sha256` | `string` | SHA-256 digest of the verified `manifest.json` |
| `cohort`, `model_name`, `session_date` | `string` | Resolved cohort, active estimator, and scoring date |
| `ranked_candidates[]` | `array` | Ordered top-K candidates with `rank`, `ticker`, `security_id`, `sector`, `score`, `risk_flags`, `unavailable_features` |
| `ranked_candidates[].technical_signal` | `object` | Signal 1 (`score`, `momentum_rank_pct`, `above_sma50`, `above_sma200`, `action`: `BUY`/`HOLD`/`SELL`/`UNAVAILABLE`, `reason`) |
| `ranked_candidates[].catalyst_news_signal` | `object` | Signal 2 (`state`: `POSITIVE`/`NEUTRAL`/`NEGATIVE`/`UNAVAILABLE`, `negative_news_or_filing_trigger`, `negative_shock_trigger`, `macro_vix_panic_trigger`, `binary_biotech`, `reasons[]`) |
| `ranked_candidates[].combined_signal_action` | `string` | Priority-resolved decision (`SELL_MACRO_PANIC` > `SELL_NEGATIVE_NEWS` > `VETO_NEGATIVE_CATALYST` > `UNAVAILABLE` > `SELL_TECHNICAL` > `BUY` > `HOLD`) |

**Null vs. Zero Semantics & Error Codes:**
- Missing inputs remain `null` and appear in `unavailable_features[]` — never coerced to `0.0`.
- `401` missing/invalid token, `403` missing `predictions.read` scope, `404` unknown `session_date`, `409` bundle SHA-256 tamper/integrity conflict, `422` validation error (unknown fields or bad symbol), `429` rate limit exceeded, `503` bundle unavailable or memory guard active.

### `GET /v1/research/cohorts/latest-shadow`

Serves the latest SHA-256 verified pre-entry shadow shortlist written by `python -m market_predictor.commands.live_shadow --mode live` or `python -m market_predictor.cohorts.shadow` (`src/market_predictor/cohorts/shadow/`, enforcing `recorded_at_utc < intended_entry_open_utc`, `research_only: true`, and `actionable: false`).

- **Query parameters:** `cohort` (`sp500` | `midcap_liquid` | `catalyst_earnings`, default `sp500`), `top_k` (`1..100`, default `5`), `exclude_binary_biotech` (default `true`), optional `decision_date` (`YYYY-MM-DD`).
- **Live execution-guardrail & free-feed fields on each candidate (explicit `null` when unavailable — never sends fixed overnight limit prices):** `ref_close_usd`, `atr_14_pct`, `median_dollar_volume_20d`, `max_unfavorable_gap_pct` (`-0.05`), `max_chase_gap_pct` (`+0.04`), `macro_2of3_stress`, `vix_backwardation`, `finra_days_to_cover`, `finra_dtc_veto`, `overnight_earnings_binary`, and `upcoming_earnings_date`.
- **Fail-closed responses:** `503` when no verified shadow snapshot exists on disk; `409` if any SHA-256 digest (`_manifest.json` or `live_scores.parquet`) or pre-entry clock check fails.

### `POST /v1/research/cohorts/monitor`

Evaluates open positions (`currently_held=true`, `hold >= 65%`) and watchlist candidates (`currently_held=false`, `buy >= 85%`) with separate `technical_signal`, `catalyst_news_signal`, and advisory `fundamental_signal` scorecards (`actionable: false`). When a verified live shadow snapshot with `live_scores.parquet` exists (and `session_date` is omitted or matches that live date), `/monitor` serves live 2026 scores and directional risk vetoes (`VETO_HIGH_DTC`, `AVOID_OVERNIGHT_BINARY`, `VETO_NEGATIVE_CATALYST`, `PARK_SPY_STRESS`, `SELL_MACRO_PANIC`); otherwise it seamlessly falls back to historical `three_cohort_v1` dates.

```json
{
  "cohort": "sp500",
  "positions": [{"ticker": "NVDA", "entry_date": "2026-11-15"}],
  "watchlist": ["MSFT", "AAPL"],
  "exclude_binary_biotech": true
}
```

- `session_date` is optional (defaults to the latest verified live shadow session when available, else the latest verified saved bundle session).
- Out-of-universe symbols explicitly return `status: "out_of_universe"` and `combined_signal_action: "UNAVAILABLE"`.
- Clients never send raw prices, headlines, or feature values (`extra="forbid"`, max `100` unique symbols across `positions` + `watchlist`).

---

## Legacy Six-Specification Return Endpoints

The canonical V1 application also retains six earlier historical return specifications (`technical`, `relationships`, and `news` profiles, each with ridge and XGBoost) under the same non-actionable `predictions.read` boundary.

## Requests

For an application, start with a daily workflow: let the configured collectors
ingest stock prices and news, publish a verified feature generation after the
nightly decision cutoff, then request forecasts for the desired tickers. These
models use daily bars and a ten-session horizon; clients do not need to stream
prices or news into the forecast endpoint. Continuous collection can update the
source pipeline independently. Historical queries do not require new collection.

`GET /v1/research/models` lists the six model ids, pinned training status and
fresh-input publication status. Missing artifacts remain unavailable; the catalog
does not fit or promote anything.

`POST /v1/research/predict` reads exact retained temporal out-of-fold predictions:

```json
{"model_id":"news_ridge","session_date":"2021-07-21","tickers":["ABT"]}
```

Only exact saved scoring sessions are accepted. No nearby session or final model
substitutes for a missing historical prediction. These already inspected sessions
are development evidence, not an untouched final test.

`POST /v1/research/forecast` calculates a fresh estimate using the frozen final
model and verified current observed features:

```json
{"model_id":"technical_ridge","tickers":["MSFT","AAPL"]}
```

An optional `as_of` must carry an explicit timezone. Omitting it uses current UTC.
A current verified feature publication must cover that decision and follow the
final model's training cutoff. Missing, stale or future inputs refuse the request.
Current fresh-input publication is a separate data requirement; the HTTP request
does not collect prices/news, build features or refit the model.

The daily input job runs `market-predictor-research publish-observed-return-features
--request <registration.json> --output-directory <new-generation>`. Its typed
registration binds adjusted stock history, separate raw decision bars, benchmark
history, observed membership and news authorities, the original research cohort,
strategy contract, feature request and three frozen model runs. The command
uses the same technical, peer, relationship and news feature calculations as
training and publishes all three profiles together. Source clocks must include
actual ingestion; historical proxy sources cannot be declared observed.
The existing saved-configuration correspondence evidence is required where a
run retains the earlier configuration names; it verifies the unchanged numerical
contract while preserving those original hashes.

After a successful verified publication, configure `forecast.publication_directory`
and its exact `forecast.publication_manifest_sha256` in the server-owned model
catalog. The API verifies that registered generation, source bytes, feature order,
population and implementation before inference. The current catalog intentionally
has no registered observed generation: historical access is verified, while fresh
requests return 503 until suitable observed sources are published. No current
fresh-data or deployment proof has been completed.

The service loads this catalog when it starts. After registering a new immutable
generation, recreate or restart the service before requesting that generation;
editing the catalog alone does not reload a running instance. Keep source collection
ahead of the 18:00 America/New_York cutoff: information first observed later cannot
be backdated into that decision. SPY remains required benchmark evidence regardless
of any approved issuer exclusions from the research cohort.

Requests accept model id, canonical US ticker symbols and the applicable date or
cutoff only. They reject unknown fields, including raw prices/news, feature values
and artifact paths. Up to 100 tickers fit the public schema; a lower
`RUNTIME_MAX_TICKERS_PER_REQUEST` also applies. The shared configured body and
principal rate limits apply before processing.

## Investment fundamental features and evaluation

These research CLI operations are separate from the six existing swing models
and HTTP forecast routes. They preserve the investment contract: 252 XNYS
sessions primary, 63 diagnostic, next-open entry, marked terminal value without
liquidation, explicit corporate events/dividend cash, prepaid 20-bp stock cost,
and stock-net minus gross SPY return. QQQ and sector holding outcomes remain
required for complete target eligibility. Do not substitute reinvested adjusted
price ratios or reuse ten-session model weights/splits.

```powershell
market-predictor-collect collect-investment-company-facts --root C:/project/market-predictor --cik 0000789019 --security-id cik:0000789019 --output C:/project/market-predictor/data/raw/investment_company_facts/0000789019/new-collection
market-predictor-research build-investment-features --root C:/project/market-predictor --request data/research/investment-request.json --request-sha256 <sha256> --output <new-feature-directory>
market-predictor-research evaluate-investment-predictions --root C:/project/market-predictor --request data/research/investment-evaluation.json --request-sha256 <sha256> --output <new-evaluation-directory>
```

Collection uses the existing configured SEC identity, client and request governor.
Each issuer has an independent immutable directory; a failed issuer does not
invalidate another completed collection. No universe exclusions are selected by
these commands. Retain approved whole-security exclusion rules and mandatory SPY.
All operations acquire the shared lease under the supplied root's `data/runtime`
and enforce the existing host/process memory guard before input work/publication.
Use the same source root as other data jobs. Inputs are hash-pinned; outputs are
new immutable directories. Never reuse a completed output directory.

The feature request is `InvestmentFeatureBuildRequest` in
`research/investment_features.py`: `company_facts_manifest` and
`acceptance_clock_manifest` each contain root-relative `path` and `sha256`;
`decisions` contains `security_id`, ten-digit `cik` and aware `decision_time`;
`scope` is explicitly `nonfinancial`; `availability_basis` is `observed` or
`reconstructed_research`. Decisions must match the collected stable identity.
The corrected SEC clock manifest must bind the retained submission archive.
Missing accession clocks exclude facts with recorded reasons, never an invented
midnight or first-seen time. Historical reconstruction remains research evidence.
Observed mode cannot use a newly collected fact before its actual retrieval.

Ordered features: `revenue_growth_ttm`, `operating_margin_ttm`,
`operating_margin_change`, `fcf_margin_ttm`, `capex_to_revenue_ttm`,
`cash_conversion_ttm`. Revenue and cash-flow arithmetic use compatible annual,
YTD and standalone-quarter periods; ratios require matching aggregate intervals.
Negative profits/cash flow are retained; nonpositive ratio denominators and
ambiguous periods produce null plus a reason. No automatic imputation occurs.
Annual/YTD bridges assume consistent accounting across filings; ordinary 10-Q
comparative revisions do not necessarily carry an amendment suffix. This remains
an explicit research assumption, not admission of audited historical features.
Exact date matching can leave 52/53-week and leap-year comparisons unavailable.
Debt, market-cap yields, DCF, consensus and AI-specific features are deferred until
their required total-debt, shares, vintage and accounting evidence is qualified.

The evaluator request is `InvestmentEvaluationRequest`: canonical `requests` and
`targets`, complete `baseline` and `candidate` prediction arrays, and an aware
`evaluation_as_of_utc`. Each prediction binds request/policy hashes, stable identity,
decision/session/horizon, model artifact identity, fit time and latest training-label
availability. Null predictions require reasons. Exact paired cohorts, strict
training-label/fit/decision ordering and outcome maturity are checked. It reports
coverage, equal-date MAE/MSE, zero-SPY-excess errors and date-level rank correlations.
Overlapping annual outcomes are not independent observations: no IID confidence
intervals, trade-return annualization or profitability claim is produced.

The same pure feature kernel serves one decision or a historical batch. Publication
retains normalized source facts, source locators/hashes, consumed fact hashes,
ordered feature-contract hash, missingness and input/code identities. This is not
an HTTP model activation. Complete historical source/label coverage, an admitted
training pipeline and prospective evaluation are still required; every generated
artifact explicitly retains false training/promotion/production flags.

### Broad investment coverage and future-return target source checks

A label is the standard machine-learning term for the outcome a model learns to
predict. Here it is a measured future investment return over 63 or 252 sessions,
including costs and comparisons with SPY, QQQ and the sector benchmark. Validating
its source data does not approve model training or establish forecast performance.

`plan-investment-coverage` freezes monthly decisions, historical sector scope and
issuer identities before collection. Its `InvestmentCoverageRequest` pins the
approved cohort, membership, SEC identity relations and identity manifest,
corrected acceptance-clock manifest, and optional reused CompanyFacts manifests.
`collect-investment-coverage` consumes the resulting roster manifest and its hash.
It collects once per issuer and retains each security class separately. Resume
uses the same request, code and source identities; completed issuer checkpoints
are immutable. Missing issuers and features remain explicit coverage rows.

SEC fact conflicts and invalid records are retained in `rejections.json` with
source locators, periods and availability clocks. Rejected versions suppress older
values for the same period, including equivalent arithmetic reconstructions.
Independent valid periods remain usable. Rejections with unidentifiable periods
conservatively block their affected concept; they never become zero or a preferred
tag value. Future rejections do not change earlier snapshots.

For recovery, the request may pin `prior_coverage_manifest`. This requires retained
CompanyFacts manifests for every eligible issuer and prohibits downloads. Create a
new roster and output directory under the corrected feature contract. The roster
must preserve the prior decision identities and population counts. `parity.json`
compares prior successful snapshots with the replayed results, recording exact
matches or field-level differences; the expected contract-hash change is separate.
Preserve historical artifacts and their pinned producer files. Never rewrite old
job identities or claim old checkpoints were produced by new code.

```powershell
market-predictor-research plan-investment-coverage --root C:/project/market-predictor --request <request.json> --request-sha256 <sha256> --output <new-roster-directory>
market-predictor-collect collect-investment-coverage --root C:/project/market-predictor --roster-manifest <roster-directory/_manifest.json> --roster-manifest-sha256 <sha256> --output <coverage-directory>
market-predictor-collect collect-investment-dividend-currencies --root C:/project/market-predictor --action-config configs/swing_corporate_action_sources.toml --action-config-sha256 <sha256> --action-archive <action-archive> --action-audit-sha256 <sha256> --output <currency-directory>
market-predictor-collect collect-ictax-distributions --root C:/project/market-predictor --request <ictax-request.json> --request-sha256 <sha256> --output <new-archive-directory>
market-predictor-research verify-ictax-distributions --root C:/project/market-predictor --manifest <archive-directory/final/_manifest.json> --manifest-sha256 <sha256>
market-predictor-research materialize-investment-labels --root C:/project/market-predictor --request <label-request.json> --request-sha256 <sha256> --output <label-directory>
```

The currency collector requests existing dividend action IDs and preserves raw
responses. Source validation requires explicit USD and unchanged entitlement terms.
Missing currency, cancellations, revisions and unsupported distributions remain
unresolved. Neither an issuer's domicile nor its stock's trading currency proves
the currency of a distribution.

The official ICTax collector uses `ICTaxArchiveRequest` in `sources/ictax.py`.
The JSON schema is `market_predictor.ictax_archive_request`; `funds` identifies
each symbol, exact ISIN and sorted payment-calendar `years`. Optional `retained`
entries identify a symbol/year and `structured`/`gross_context` pairs, each with
hash-pinned `body` and `receipt` sources. Retry count, timeout and retry pause are
bounded request fields. Anonymous session credentials remain in memory.

Structured and HTML responses have separate immutable checkpoints. Interrupted
collection resumes with the same request and producer; verification replays the
request, source bytes and receipts. Missing years remain local gaps and later
years/funds continue. Conflicting identity, hashes or receipts stop the job. A
completed archive is immutable; reuse successful pairs in a new pinned request
when retrying remaining gaps or changing the producer. Preserved legacy receipts
do not acquire invented HTTP status or historical capture clocks.

These fund-year responses are source evidence, not admitted distribution events.
Dividend currency and any explicit issuer amount correction still require the
existing exact event validators. Payment year can differ from ex-date year;
neither fund domicile, tax rounding nor capital-gain totals can replace those
checks. Collection and verification cannot authorize training or predictions.

The investment raw-candle request uses schema
`market_predictor.investment_raw_acquisition_request`. It pins the gap inventory,
source selection, roster rows, parent plan authority and retained action query
with `path`/`sha256`, and sets `outcome_end` to `2025-05-30`. The plan reconstructs
exact missing XNYS sessions from those authorities before collection.

```powershell
market-predictor-research plan-investment-raw-candles --root C:/project/market-predictor --request <request.json> --output <new-plan-directory>
market-predictor-collect collect-investment-raw-candles --root C:/project/market-predictor --request <request.json> --plan <plan-directory> --plan-authority-sha256 <sha256> --output <archive-directory>
market-predictor-research verify-investment-raw-candles --root C:/project/market-predictor --request <request.json> --plan <plan-directory> --plan-authority-sha256 <sha256> --archive <archive-directory>
```

Collection reuses the serial raw SIP daily transport and retained action queries.
Unavailable stock units remain local gaps while other units continue. A benchmark
must contain every required session before its unit is complete. Interrupted
archives retain immutable attempts and verified completed units for resume.
The report distinguishes requested, captured and missing sessions; collection
does not grant stock identity, accounting, label or model admission.

The optional label-request `raw_source_extension` binds `acquisition_request`,
`plan_directory`, `plan_authority_sha256`, `archive_directory` and
`benchmark_tax_archive` (the two source references include `path`/`sha256`).
It replays transport, official benchmark identities, terminal-year tax identity
and retained actions before composing nonoverlapping benchmark sources. Capture
clocks remain per source. All new stock artifacts stay in the acquisition audit
and outside usable segments; missing stock outcomes remain unresolved. The
frozen swing end of May 28, 2024 and existing source selections remain unchanged.

An exact special-cash distribution can use the generic
`occ_special_cash_distribution` contract: retained official PDF and collector
receipt, exact fund/CUSIP/amount/dates, and independent USD-per-share proof.
Any payable-date disagreement stays explicit. Its supported economic treatment
is only the existing nominal unpaid, nontradable entitlement; this does not
establish payment or reinvestment or waive other action conflicts.

The label request is `InvestmentLabelMaterializationRequest` in
`research/investment_labels.py`. It pins `roster_manifest`, `target_config` and
optional `currency_manifest`, each with `path` and `sha256`. It also requires
`nominal_unpaid_claim_valuation: true` and an aware `evaluation_as_of_utc`.
Source validation and availability by that frozen evaluation cutoff are
reported separately. Verification performed after the cutoff cannot be claimed
available before it. Per-security checkpoints retain all requested decisions and
horizons; the final artifact indexes them without loading the whole target corpus
into memory.

Each target row reports `status: source_validated` when its required prices,
security identities and corporate-action evidence pass the source checks, or
`status: unresolved` with specific missing reasons. Reports count these rows as
`source_validated_rows`. `available_by_evaluation_as_of` separately records whether
the evidence was available by the requested cutoff. All training, promotion and
production flags remain false. The existing roster input field
`qualification_reasons` describes population eligibility, such as an excluded
security or an out-of-scope sector; it does not certify a future-return target.

Investment labels use raw SIP prices and the shared holding evaluator over exact
63/252-session windows. Ordinary verified dividend entitlements may be valued as
unpaid, nontradable receivables under an explicit nominal-value research policy.
That valuation does not establish payment, spendable cash or reinvestment. Source
capture and membership verification clocks constrain label availability now;
reconstructed historical membership does not establish historical observation.
All required stock, SPY, QQQ and sector components must pass the source checks. Incomplete paths
retain reasons; adjusted prices and ten-session swing labels cannot replace them.

## Results and errors

`predicted_excess_return` is the signed ten-session stock net return minus SPY
gross return as a fraction. `-0.012` means -1.2 percentage points relative to SPY,
not a probability. JSON `null` means unavailable and differs from a genuine
`0.0`. Responses identify their historical/fresh prediction basis and exact model
and input provenance. Every estimate remains research-only and non-actionable.

Failures use the shared API envelope:

```json
{"error":{"code":"prediction_not_ready","message":"Prediction inputs or models are not ready.","correlation_id":"request-correlation-id","retryable":true}}
```

| Status | Meaning |
| --- | --- |
| 401 / 403 | Missing/invalid bearer token or insufficient scope |
| 404 | Unknown model id |
| 409 | Pinned model or retained artifacts conflict with the expected bytes/contracts |
| 413 | Request exceeds the configured body limit |
| 422 | Invalid request or too many tickers |
| 429 | Principal rate limit exceeded |
| 503 | Required historical session, fresh inputs or forecast resources unavailable |

`x-correlation-id` accompanies responses. Rate-limited responses also provide
`retry-after`; use the error's `retryable` flag when deciding whether to retry.
