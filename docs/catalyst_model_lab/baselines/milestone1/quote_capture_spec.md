# Raw Pre-Release Option Quote Capture Specification

**Status:** Blocked Quote Cohort within surveyed local roots (`0` qualified raw two-sided option quote archives found in surveyed directories).  
**Why blocked:** Discovered local OPRA archives (`option_chain.parquet`, `options_metrics.parquet`) store derived summaries built from `5Min` option trade bars (15-minute closing window, 300s spot skew, DTE `[2, 35]`) and `1Day` VWAP proxies. Per `PLAN.md` §1.2–1.3 and §1.6, neither trade bars nor daily VWAP proxies may substitute for genuine as-of two-sided quotes.

## 1. Capture Trigger and Universe Scope
- Start from a **dated, prospectively captured earnings calendar** reconciled against primary issuer releases (all eligible issuers on the target universe, never filtered to tickers known to have liquid options).
- Bind every issuer to a dated **permanent issuer/security ID** (e.g., CIK) and dated **XNYS/universe membership** valid as of the event date.
- Capture quotes on the **prior XNYS regular session** for every issuer scheduled to report between `prior_session_close_utc` and `next_session_open_utc`, plus a safety buffer for unscheduled releases.
- Record **negative coverage** explicitly (`no_listed_options`, `no_qualifying_expiry_1_to_14d`, `empty_closing_window_quotes`, `provider_error`) so the denominator remains complete.

## 2. Predetermined Closing Anchor & Clock Semantics
- **Window:** Last 5 minutes of the preceding XNYS regular session: `[prior_session_close_utc - 5m, prior_session_close_utc]` (`12:55–13:00` New York on early-close sessions, `15:55–16:00` New York on regular sessions).
- **Predetermined closing anchor:** Exact XNYS session close (`prior_session_close_utc`, or predeclared offset inside the 5-minute window). Both call and put quote timestamps and synchronized underlying spot timestamp must be within `<= 60` seconds of this predetermined anchor and mutually within `<= 60` seconds of each other.
- **Strict pre-release invariant:** Every captured option quote timestamp and synchronized underlying spot timestamp must satisfy `quote_timestamp_utc < first_public_release_utc` and `spot_timestamp_utc < first_public_release_utc`. If the release coincides with the close, quotes at exact close are rejected; only quotes strictly before close qualify.
- **Prospective local receipts:** Persist both `exchange_quote_timestamp_utc` and non-null `local_receipt_utc` (plus bar/VIX availability timestamps), requiring `quote_timestamp_utc <= local_receipt_utc <= decision_cutoff_utc`. Never stamp a retrospective download time as an as-of receipt.

## 3. Required Contract & Quote Schema (Parquet / JSONL + SHA-256 Manifest)
| Field | Type | Requirement |
| --- | --- | --- |
| `contract_symbol` | string | Standard OCC contract symbol |
| `underlying_issuer_id` | string | Permanent issuer/security ID (e.g., `cik:0000320193`) |
| `underlying_ticker` | string | As-traded ticker on `prior_session_date` |
| `expiration_date` | date | Strict filter: `entry_session_date < expiration_date <= entry_session_date + 14 calendar days` |
| `option_type` | enum | `"call"` or `"put"` |
| `strike` | float64 | Unadjusted as-traded contract strike |
| `multiplier` | int32 | Must equal `100` |
| `is_standard` | bool | Must be `true` |
| `is_adjusted` | bool | Must be `false` |
| `quote_timestamp_utc` | timestamp[us, UTC] | OPRA quote timestamp |
| `local_receipt_utc` | timestamp[us, UTC] | Collector receive timestamp (required in prospective mode) |
| `bid` | float64 | Positive, finite bid price (`bid > 0`) |
| `ask` | float64 | Positive, finite ask price (`ask >= bid`, uncrossed) |
| `bid_size` | int32 | Displayed bid contract size (`bid_size > 0`) |
| `ask_size` | int32 | Displayed ask contract size (`ask_size > 0`) |
| `source_type` | enum | Must be `"raw_two_sided_quote"` |
| `raw_payload_sha256` | string | SHA-256 of immutable transport response bytes |

## 4. Synchronized Underlying Spot & Corporate Action Companion Capture
- Capture raw, as-traded SIP NBBO midpoint / spot quotes (`sip_spot_quote`) with `ticker`, `issuer_id`, `spot_timestamp_utc`, `spot_price`, `local_receipt_utc`, `price_basis="raw_as_traded"`, and `raw_payload_sha256`.
- Capture verified SIP `prior_session_date` raw close, `entry_session_date` raw open (with `open_available_at_utc <= decision_cutoff_utc`), and reconciled intervening corporate actions (`ex_date` in `(prior_session_date, entry_session_date]`) before computing `signed_gap`.
