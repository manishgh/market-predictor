# Market Predictor V1 API — Three-Cohort & Live Shadow Service

The canonical V1 FastAPI service (`src/market_predictor/api.py`) exposes **only** the active Three-Cohort research and nightly live-shadow endpoints (`sp500`, `midcap_liquid`, `catalyst_earnings`) alongside operational health and metrics routes.

The older 6-model return endpoints (`/v1/research/models`, `/v1/research/predict`, `/v1/research/forecast`) and the unused `/v1/predictions/swing` endpoint have been retired. Every cohort endpoint enforces Bearer authentication (`predictions.read` scope) and returns `research_only: true` and `actionable: false`.

Start the server locally:

```powershell
$env:API_ENVIRONMENT = "development"
$env:API_AUTH_MODE = "development"
$env:API_DEVELOPMENT_BEARER_TOKEN = "replace-with-a-private-token-at-least-32-chars"
.venv\Scripts\uvicorn.exe market_predictor.api:create_app --factory --host 127.0.0.1 --port 8000
```

In development mode, open `/docs` (Swagger UI) or `/openapi.json`. In `entra` production mode, interactive docs are disabled and JWT verification uses the configured issuer, audience, and local JWKS.

---

## Health & Operational Endpoints

- `GET /v1/health/live` — returns `200 {"status": "ok"}` while the process is running (no auth).
- `GET /v1/health/ready` — returns `200` when the SHA-256 verified `three_cohort_v1` bundle is readable; `503` otherwise (no auth).
- `GET /v1/operations/health` — returns bundle SHA-256 and latest live shadow snapshot status (`operations.read` scope).
- `GET /v1/metrics` — returns bounded request counters and process memory telemetry (`metrics.read` scope).

---

## Three-Cohort & Two-Signal Endpoints (`predictions.read`)

These routes serve SHA-256-verified outputs from `data/research/research_lane/models/three_cohort_v1` and nightly pre-entry snapshots from `data/research/research_lane/three_cohort_shadow` across `sp500`, `midcap_liquid`, and `catalyst_earnings`.

### `GET /v1/research/cohorts`

Lists all three cohorts, their bundle SHA-256 digests, model names, horizons, saved out-of-sample session date ranges, pre-registered acceptance flags, and explicit `actionable: false` status.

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

### `GET /v1/research/cohorts/latest-shadow`

Serves the latest SHA-256 verified pre-entry shadow shortlist written by `python -m market_predictor.commands.live_shadow --mode live` (`src/market_predictor/cohorts/shadow/`, enforcing `recorded_at_utc < intended_entry_open_utc`, `research_only: true`, and `actionable: false`).

- **Query parameters:** `cohort` (`sp500` | `midcap_liquid` | `catalyst_earnings`, default `sp500`), `top_k` (`1..100`, default `5`), `exclude_binary_biotech` (default `true`), optional `decision_date` (`YYYY-MM-DD`).
- **Live execution-guardrail & free-feed fields on each candidate (explicit `null` when unavailable — never sends fixed overnight limit prices):** `ref_close_usd`, `atr_14_pct`, `median_dollar_volume_20d`, `max_unfavorable_gap_pct` (`-0.05`), `max_chase_gap_pct` (`+0.04`), `macro_2of3_stress`, `vix_backwardation`, `finra_days_to_cover`, `finra_dtc_veto`, `overnight_earnings_binary`, and `upcoming_earnings_date`.
- **Fail-closed responses:** `503` when no verified shadow snapshot exists on disk; `409` if any SHA-256 digest (`_manifest.json` or `live_scores.parquet`) or pre-entry clock check fails.

### `POST /v1/research/cohorts/monitor`

Evaluates open positions (`currently_held=true`, `hold >= 65%` for `sp500` or Stage-2 `top_k / hold_rank_buffer` hysteresis for `midcap_liquid`) and watchlist candidates (`currently_held=false`, `buy >= 85%`) with separate `technical_signal`, `catalyst_news_signal`, and advisory `fundamental_signal` scorecards (`actionable: false`).

When a verified live shadow snapshot with `live_scores.parquet` exists (and `session_date` is omitted or matches that live date), `/monitor` serves live scores, `catalyst_news_signal.market_context` (peer-median return, breadth, downgrade recovery, `target_only_ids`, `speculative_earnings_ids`, and peer policy reports), and directional risk vetoes (`VETO_HIGH_DTC`, `AVOID_OVERNIGHT_BINARY`, `VETO_NEGATIVE_CATALYST`, `PARK_SPY_STRESS`, `SELL_MACRO_PANIC`); otherwise it falls back to historical `three_cohort_v1` dates.

```json
{
  "cohort": "sp500",
  "positions": [{"ticker": "NVDA", "entry_date": "2026-11-15"}],
  "watchlist": ["MU", "NKE"],
  "exclude_binary_biotech": true
}
```

- `session_date` is optional (defaults to the latest verified live shadow session when available, else the latest verified saved bundle session).
- Out-of-universe symbols explicitly return `status: "out_of_universe"` and `combined_signal_action: "UNAVAILABLE"`.
- Clients never send raw prices, headlines, or feature values (`extra="forbid"`, max `100` unique symbols across `positions` + `watchlist`).

---

## Errors & Observability

All non-200 responses use the shared opaque error envelope:

```json
{"error":{"code":"prediction_not_ready","message":"Prediction inputs or models are not ready.","correlation_id":"request-correlation-id","retryable":true}}
```

| Status | Meaning |
| --- | --- |
| `401` / `403` | Missing/invalid bearer token or insufficient scope |
| `404` | Unknown session date or retired route |
| `409` | Bundle or shadow snapshot SHA-256 integrity conflict |
| `413` | Request exceeds configured body limit |
| `422` | Invalid request body, unknown field, or too many tickers |
| `429` | Principal rate limit exceeded |
| `503` | Bundle or shadow snapshot unavailable |

Every response includes `x-correlation-id`; `429` responses include `retry-after`.
