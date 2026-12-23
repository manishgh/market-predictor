# Market Predictor V1 API

Read-only. Every research route needs a Bearer token with the `predictions.read` scope and returns `research_only: true` and `actionable: false`.

The four predictions per stock are under [Predictions for any stock](#predictions-for-any-stock).

Under `/v1/research/cohorts`, only `midcap_liquid` is served. `sp500` and `catalyst_earnings` were retired on 2026-12-22; asking for them returns `422`.

```powershell
$env:API_ENVIRONMENT = "development"
$env:API_AUTH_MODE = "development"
$env:API_DEVELOPMENT_BEARER_TOKEN = "replace-with-a-private-token-at-least-32-chars"
.\scripts\start_api_server.ps1
```

On this workstation the Windows task `MarketPredictorApiServer` runs the API at sign-in on `127.0.0.1:8000`, reachable from this PC only. It checks every five minutes and starts the API again if it stopped. `scripts\install_api_server_task.ps1` installs the task; the logs are in `data\runtime\api_logs`. After a code change, stop and start the task.

In development mode the interactive docs are at `/docs`. In `entra` mode they are off, and tokens are checked against the configured issuer, audience and local JWKS file.

## Health and operations

- `GET /v1/health/live`: `200` while the process runs. No token.
- `GET /v1/health/ready`: `200` when the saved model bundle is readable, otherwise `503`. No token.
- `GET /v1/operations/health`: bundle hash and latest snapshot status (`operations.read`).
- `GET /v1/metrics`: request counters and process memory (`metrics.read`).

## Research routes

### `GET /v1/research/cohorts`

The cohort with its model name, hashes, saved date range and `acceptance_passed`.

### `GET /v1/research/cohorts/latest-shadow`

The newest nightly shortlist. Query: `cohort` (default `midcap_liquid`), `top_k` (1 to 100, default 5), `exclude_binary_biotech` (default `true`), `decision_date` (optional, `YYYY-MM-DD`).

Each stock carries `ref_close_usd`, `atr_14_pct`, `median_dollar_volume_20d`, `max_unfavorable_gap_pct`, `max_chase_gap_pct`, `macro_2of3_stress`, `vix_backwardation`, `finra_days_to_cover`, `finra_dtc_veto`, `overnight_earnings_binary` and `upcoming_earnings_date`. A value that is not known is `null`.

### `POST /v1/research/cohorts/monitor`

What the latest snapshot says about stocks you hold or watch.

```json
{
  "cohort": "midcap_liquid",
  "positions": [{"ticker": "FIX", "entry_date": "2026-12-15"}],
  "watchlist": ["EME"],
  "exclude_binary_biotech": true
}
```

A stock outside the scored list returns `status: "out_of_universe"` and `combined_signal_action: "UNAVAILABLE"`. `fundamental_signal` stays in the response with `null` values until a model built on company fundamentals passes. At most 100 symbols per request.

### `POST /v1/research/cohorts/predict`

Saved test-period predictions of the bundle for one exact `session_date`. Body: `cohort`, `session_date`, `top_k` (default 15), `tickers` (optional, at most 100), `exclude_binary_biotech`. A date that is not in the bundle is never replaced by a nearby one.

## Predictions for any stock

Four predictions side by side, for display only. They are calculated once a night after the US close and are the same all day. Nothing here is an order, and `news` is not used by any of them except the mid-cap action, where it can only block.

### `POST /v1/research/predictions`

```json
{"tickers": ["NVDA", "FIX", "BRK.B"]}
```

At most 100 symbols per request (`RUNTIME_MAX_TICKERS_PER_REQUEST`). Each stock gets `midcap`, `sp500`, `earnings` and `general`. Each of these has a `status`:

- `predicted`: the values below are filled in.
- `not_covered`: the model does not apply to this stock; `reason` says why.
- `unavailable`: the saved file is missing or damaged; `reason` says which.

`sources` gives the `decision_date` of the files, and `is_latest_session: false` when a newer session has closed since.

| Prediction | For | Main fields |
|---|---|---|
| `midcap` | Liquid US stocks from $1.5 billion outside the S&P 500 | `rank` of `stocks_ranked`, `action`, `explanation` |
| `sp500` | S&P 500 companies | `rank` of `companies_ranked` (`null` when too weak for a score), `rule` (`may_buy`, `keep_only`, `sell`), `picked` for the best 15 |
| `earnings` | Stocks from $1.5 billion with at least one known report in the past year | `expected_move_pct` (middle estimate), `move_low_pct` to `move_high_pct` (6 of 10 reports should land inside), `usual_move_pct` (average of the last reports), `last_reports`, `report_date`, `report_time`, `reaction_session` |
| `general` | Stocks from $300 million and $5 with $1 million traded a day | `range_low_pct` to `range_high_pct` (8 of 10 results should land inside), `rank_pct` (100 is best), `beat_spy_share_pct` |

- Earnings moves have no sign and are measured against SPY on the session that reacts. They describe a report before the next session; for a report weeks away they will still change.
- `up_share_pct` and `beat_spy_share_pct` are not the model's own claim. They are how often stocks with a similar score really went up in the test years.
- General results run from the next open over 21 sessions, against SPY.

### `GET /v1/research/predictions/earnings?days=7`

Companies whose report moves the price within `days` calendar days (1 to 60), soonest first, largest expected move first. Same fields as `earnings` above.

### `GET /v1/research/predictions/models`

What each prediction means, how far to trust it, and its measured results year by year.

### Actions

`combined_signal_action` is `BUY`, `HOLD`, `SELL_TECHNICAL` (rank too low), `UNAVAILABLE`, or a risk stop: `SELL_NEGATIVE_NEWS`, `SELL_MACRO_PANIC`, `VETO_NEGATIVE_CATALYST`, `VETO_HIGH_DTC`, `HOLD_MISSING_FINRA_DTC`, `AVOID_OVERNIGHT_BINARY`, `PARK_SPY_STRESS`. News and filings can only stop or remove a stock. They never turn it into a `BUY`.

## Errors

```json
{"error":{"code":"prediction_not_ready","message":"Prediction inputs or models are not ready.","correlation_id":"request-correlation-id","retryable":true}}
```

| Status | Meaning |
| --- | --- |
| `401` / `403` | Missing or invalid token, or missing scope |
| `404` | Unknown session date or retired route |
| `409` | A saved file does not match its hash (`/cohorts` routes; `/predictions` answers `unavailable` instead) |
| `413` | Request body too large |
| `422` | Invalid body, unknown field, retired cohort or too many symbols |
| `429` | Too many requests (`retry-after` is set) |
| `503` | Bundle or snapshot not available |

Every response includes `x-correlation-id`.
