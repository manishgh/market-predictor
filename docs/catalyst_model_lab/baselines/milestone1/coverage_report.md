# Milestone 1 Offline Coverage Audit Report

- **Schema:** `catalyst_model_lab.milestone1.v3`
- **Feature Config SHA-256:** `90de02055a73321c4b5dce77f66fe977e898e3635d0bb2475d2ada971f60a2a9`
- **Quote Cohort Status (Surveyed Roots):** `BLOCKED_DERIVED_ONLY_IN_SURVEYED_ROOTS`
- **Survey Completeness:** `partial_surveyed_roots_only` (`187` tabular files inspected, `0` unreadable, `20` skipped subdirs, `65` uninspected sibling boundaries)
- **Qualified Raw Option Quote Archives Found:** `0`
- **Scope Disclaimer:** Surveyed-only scope: inventory and counts apply strictly to the listed surveyed_roots (excluding documented skipped_directories and uninspected_boundaries) and do not assert universal absence outside surveyed paths.

## 1. Diagnostic Coverage vs Evidence-Qualified Executable Arms

| Cohort | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B (Options) | Arm C (VIX) | Arm D (All 4) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mp_sp500_issuer_earnings_20190709_20260708` | 9064 | 6305 | 6304 | 0 | 0 | 0 | 0 | 0 |
| `tradingflow_finviz_calendar_20260616_20261116` | 6361 | 6274 | 12 | 0 | 0 | 0 | 0 | 0 |

## 2. Remaining Data Blockers (Why Executable Arms Are 0)

- **Option Quotes:** Surveyed 3 existing root(s) out of 4 configured root(s) (187 tabular files inspected, including neutral filenames); found 0 qualified raw two-sided option quote archives and 4 derived summary directory group(s).
- **Option Quotes:** Discovered option_chain.parquet / options_metrics.parquet files lack required raw quote columns: ['ask', 'ask_size', 'bid', 'bid_size', 'contract_symbol', 'expiration_date', 'is_adjusted', 'is_standard', 'multiplier', 'option_type', 'quote_timestamp_utc', 'share_unit_basis', 'source_type', 'strike', 'underlying_ticker'].
- **Option Quotes:** Per PLAN.md Section 1.2 and 1.6, daily option VWAP and trade-bar summaries must never be substituted for genuine as-of two-sided quotes.
- **Historical Earnings Calendar & Confirmation (2019–2026-07):** Market Predictor `issuer_event_family` rows are `provider_publication_proxy` headline regex matches (`production_eligible=False`) with no dated historical earnings calendar denominator.
- **TradingFlow Calendar Denominator, Confirmation & Membership (2026-06..2026-11):** 4213 of 6361 Finviz calendar rows have `FirstSeenAtUtc` strictly after UTC `decision_cutoff_utc` or missing; 0 snapshots cite independent primary issuer/SEC evidence (1676 are third-party `alpaca`/`finviz` news proxies only); no dated XNYS membership or permanent CIK archive covers dates after 2026-07-08; Market Predictor SIP bars end 2026-07-08.
- **Underlying Price Basis & Corporate Actions:** `stock_bars.parquet` uses `adjustment='all'` (total-return adjusted) and `swing_corporate_action_sources_canonical` has `accounting_eligible=false, absence_of_actions_proven=false`.

## 3. Breakdown by Catalyst Source (Combined Local Denominator)

| Catalyst Source | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `mp_alpaca_issuer_family_alpaca` | 9064 | 6305 | 6304 | 0 | 0 | 0 | 0 | 0 |
| `tradingflow_backfilled_news_proxy_finviz` | 100 | 88 | 0 | 0 | 0 | 0 | 0 | 0 |
| `tradingflow_finviz_calendar_unconfirmed` | 4685 | 4648 | 12 | 0 | 0 | 0 | 0 | 0 |
| `tradingflow_news_proxy_finviz` | 1576 | 1538 | 0 | 0 | 0 | 0 | 0 | 0 |

## 4. Breakdown by Liquidity / Market-Cap Bucket (Combined Local Denominator)

| Liquidity Bucket | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `large_cap_10b_200b` | 1355 | 1337 | 11 | 0 | 0 | 0 | 0 | 0 |
| `mega_cap_ge_200b` | 109 | 109 | 1 | 0 | 0 | 0 | 0 | 0 |
| `micro_cap_lt_300m` | 1230 | 1196 | 0 | 0 | 0 | 0 | 0 | 0 |
| `mid_cap_2b_10b` | 1791 | 1771 | 0 | 0 | 0 | 0 | 0 | 0 |
| `small_cap_300m_2b` | 1876 | 1861 | 0 | 0 | 0 | 0 | 0 | 0 |
| `sp500_constituent` | 9054 | 6303 | 6302 | 0 | 0 | 0 | 0 | 0 |
| `unknown` | 10 | 2 | 2 | 0 | 0 | 0 | 0 | 0 |

## 5. Breakdown by Month (Combined Local Denominator)

| Month | Total | Diag Overnight | Diag Gap+VIX | Qualified Window | Arm A | Arm B | Arm C | Arm D |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `2019-07` | 88 | 70 | 70 | 0 | 0 | 0 | 0 | 0 |
| `2019-08` | 44 | 40 | 40 | 0 | 0 | 0 | 0 | 0 |
| `2019-09` | 18 | 10 | 10 | 0 | 0 | 0 | 0 | 0 |
| `2019-10` | 61 | 40 | 40 | 0 | 0 | 0 | 0 | 0 |
| `2019-11` | 28 | 20 | 20 | 0 | 0 | 0 | 0 | 0 |
| `2019-12` | 13 | 9 | 9 | 0 | 0 | 0 | 0 | 0 |
| `2020-01` | 60 | 39 | 39 | 0 | 0 | 0 | 0 | 0 |
| `2020-02` | 41 | 29 | 29 | 0 | 0 | 0 | 0 | 0 |
| `2020-03` | 24 | 15 | 15 | 0 | 0 | 0 | 0 | 0 |
| `2020-04` | 84 | 65 | 65 | 0 | 0 | 0 | 0 | 0 |
| `2020-05` | 57 | 52 | 52 | 0 | 0 | 0 | 0 | 0 |
| `2020-06` | 18 | 13 | 13 | 0 | 0 | 0 | 0 | 0 |
| `2020-07` | 184 | 156 | 156 | 0 | 0 | 0 | 0 | 0 |
| `2020-08` | 62 | 59 | 59 | 0 | 0 | 0 | 0 | 0 |
| `2020-09` | 25 | 22 | 22 | 0 | 0 | 0 | 0 | 0 |
| `2020-10` | 213 | 195 | 195 | 0 | 0 | 0 | 0 | 0 |
| `2020-11` | 89 | 83 | 83 | 0 | 0 | 0 | 0 | 0 |
| `2020-12` | 27 | 25 | 25 | 0 | 0 | 0 | 0 | 0 |
| `2021-01` | 149 | 140 | 140 | 0 | 0 | 0 | 0 | 0 |
| `2021-02` | 210 | 193 | 193 | 0 | 0 | 0 | 0 | 0 |
| `2021-03` | 39 | 30 | 30 | 0 | 0 | 0 | 0 | 0 |
| `2021-04` | 214 | 198 | 198 | 0 | 0 | 0 | 0 | 0 |
| `2021-05` | 120 | 105 | 105 | 0 | 0 | 0 | 0 | 0 |
| `2021-06` | 29 | 21 | 21 | 0 | 0 | 0 | 0 | 0 |
| `2021-07` | 271 | 221 | 221 | 0 | 0 | 0 | 0 | 0 |
| `2021-08` | 153 | 129 | 129 | 0 | 0 | 0 | 0 | 0 |
| `2021-09` | 31 | 18 | 18 | 0 | 0 | 0 | 0 | 0 |
| `2021-10` | 202 | 139 | 139 | 0 | 0 | 0 | 0 | 0 |
| `2021-11` | 100 | 70 | 70 | 0 | 0 | 0 | 0 | 0 |
| `2021-12` | 34 | 22 | 22 | 0 | 0 | 0 | 0 | 0 |
| `2022-01` | 186 | 146 | 146 | 0 | 0 | 0 | 0 | 0 |
| `2022-02` | 290 | 245 | 245 | 0 | 0 | 0 | 0 | 0 |
| `2022-03` | 53 | 36 | 36 | 0 | 0 | 0 | 0 | 0 |
| `2022-04` | 296 | 220 | 220 | 0 | 0 | 0 | 0 | 0 |
| `2022-05` | 195 | 151 | 151 | 0 | 0 | 0 | 0 | 0 |
| `2022-06` | 31 | 20 | 20 | 0 | 0 | 0 | 0 | 0 |
| `2022-07` | 306 | 220 | 220 | 0 | 0 | 0 | 0 | 0 |
| `2022-08` | 234 | 175 | 175 | 0 | 0 | 0 | 0 | 0 |
| `2022-09` | 26 | 19 | 19 | 0 | 0 | 0 | 0 | 0 |
| `2022-10` | 251 | 199 | 199 | 0 | 0 | 0 | 0 | 0 |
| `2022-11` | 132 | 101 | 101 | 0 | 0 | 0 | 0 | 0 |
| `2022-12` | 29 | 11 | 11 | 0 | 0 | 0 | 0 | 0 |
| `2023-01` | 75 | 39 | 39 | 0 | 0 | 0 | 0 | 0 |
| `2023-02` | 83 | 44 | 44 | 0 | 0 | 0 | 0 | 0 |
| `2023-03` | 37 | 24 | 24 | 0 | 0 | 0 | 0 | 0 |
| `2023-04` | 186 | 120 | 120 | 0 | 0 | 0 | 0 | 0 |
| `2023-05` | 180 | 140 | 140 | 0 | 0 | 0 | 0 | 0 |
| `2023-06` | 46 | 37 | 37 | 0 | 0 | 0 | 0 | 0 |
| `2023-07` | 134 | 78 | 78 | 0 | 0 | 0 | 0 | 0 |
| `2023-08` | 89 | 54 | 54 | 0 | 0 | 0 | 0 | 0 |
| `2023-09` | 36 | 27 | 27 | 0 | 0 | 0 | 0 | 0 |
| `2023-10` | 136 | 70 | 70 | 0 | 0 | 0 | 0 | 0 |
| `2023-11` | 103 | 62 | 62 | 0 | 0 | 0 | 0 | 0 |
| `2023-12` | 23 | 18 | 18 | 0 | 0 | 0 | 0 | 0 |
| `2024-01` | 113 | 74 | 74 | 0 | 0 | 0 | 0 | 0 |
| `2024-02` | 164 | 118 | 118 | 0 | 0 | 0 | 0 | 0 |
| `2024-03` | 47 | 30 | 30 | 0 | 0 | 0 | 0 | 0 |
| `2024-04` | 144 | 94 | 94 | 0 | 0 | 0 | 0 | 0 |
| `2024-05` | 111 | 70 | 69 | 0 | 0 | 0 | 0 | 0 |
| `2024-06` | 38 | 21 | 21 | 0 | 0 | 0 | 0 | 0 |
| `2024-07` | 204 | 109 | 109 | 0 | 0 | 0 | 0 | 0 |
| `2024-08` | 119 | 79 | 79 | 0 | 0 | 0 | 0 | 0 |
| `2024-09` | 44 | 28 | 28 | 0 | 0 | 0 | 0 | 0 |
| `2024-10` | 214 | 108 | 108 | 0 | 0 | 0 | 0 | 0 |
| `2024-11` | 92 | 54 | 54 | 0 | 0 | 0 | 0 | 0 |
| `2024-12` | 40 | 26 | 26 | 0 | 0 | 0 | 0 | 0 |
| `2025-01` | 143 | 88 | 88 | 0 | 0 | 0 | 0 | 0 |
| `2025-02` | 168 | 109 | 109 | 0 | 0 | 0 | 0 | 0 |
| `2025-03` | 39 | 21 | 21 | 0 | 0 | 0 | 0 | 0 |
| `2025-04` | 98 | 47 | 47 | 0 | 0 | 0 | 0 | 0 |
| `2025-05` | 86 | 43 | 43 | 0 | 0 | 0 | 0 | 0 |
| `2025-06` | 29 | 14 | 14 | 0 | 0 | 0 | 0 | 0 |
| `2025-07` | 91 | 45 | 45 | 0 | 0 | 0 | 0 | 0 |
| `2025-08` | 76 | 44 | 44 | 0 | 0 | 0 | 0 | 0 |
| `2025-09` | 30 | 12 | 12 | 0 | 0 | 0 | 0 | 0 |
| `2025-10` | 142 | 57 | 57 | 0 | 0 | 0 | 0 | 0 |
| `2025-11` | 75 | 39 | 39 | 0 | 0 | 0 | 0 | 0 |
| `2025-12` | 51 | 25 | 25 | 0 | 0 | 0 | 0 | 0 |
| `2026-01` | 122 | 71 | 71 | 0 | 0 | 0 | 0 | 0 |
| `2026-02` | 258 | 189 | 189 | 0 | 0 | 0 | 0 | 0 |
| `2026-03` | 42 | 22 | 22 | 0 | 0 | 0 | 0 | 0 |
| `2026-04` | 240 | 88 | 88 | 0 | 0 | 0 | 0 | 0 |
| `2026-05` | 144 | 60 | 60 | 0 | 0 | 0 | 0 | 0 |
| `2026-06` | 113 | 95 | 37 | 0 | 0 | 0 | 0 | 0 |
| `2026-07` | 1369 | 1346 | 11 | 0 | 0 | 0 | 0 | 0 |
| `2026-08` | 1637 | 1628 | 0 | 0 | 0 | 0 | 0 | 0 |
| `2026-09` | 13 | 10 | 0 | 0 | 0 | 0 | 0 | 0 |
| `2026-10` | 982 | 982 | 0 | 0 | 0 | 0 | 0 | 0 |
| `2026-11` | 2302 | 2249 | 0 | 0 | 0 | 0 | 0 | 0 |

## 6. Independent Source & Qualification Status Counts (Combined)

- **`membership_status`:** `{"expired_membership_span": 2, "unverified_membership": 6355, "verified_member": 9068}`
- **`issuer_id_status`:** `{"expired_identity_mapping": 23, "missing_identity_mapping": 968, "unverified_ticker_only": 6345, "verified_permanent_id": 8089}`
- **`release_confirmation_basis`:** `{"calendar_only_unconfirmed": 4685, "news_proxy_only": 10740}`
- **`event_status`:** `{"expired_identity_mapping": 18, "expired_membership_span": 2, "release_at_or_after_entry_open": 2846, "unconfirmed_release": 13, "unverified_issuer_identity": 724, "unverified_membership": 6261, "unverified_news_proxy_only": 5561}`
- **`gap_status`:** `{"missing_entry_open": 1, "missing_prior_close": 6348, "valid": 9076}`
- **`options_status`:** `{"blocked_no_raw_quote_archive_in_surveyed_roots": 15425}`
- **`vix_status`:** `{"valid": 15425}`
- **`row_status`:** `{"excluded_event:expired_identity_mapping": 18, "excluded_event:expired_membership_span": 2, "excluded_event:release_at_or_after_entry_open": 2846, "excluded_event:unconfirmed_release": 13, "excluded_event:unverified_issuer_identity": 724, "excluded_event:unverified_membership": 6261, "excluded_event:unverified_news_proxy_only": 5561}`

## 7. Archive Provenance Inventory (SHA-256 Bound)

| Category | Source Type | Clock Semantics | Rows | Date Range | SHA-256 (prefix) |
| --- | --- | --- | ---: | --- | --- |
| `corporate_actions` | `alpaca_corporate_actions_checkpoint` | `historical_exchange_time_diagnostic` | - | - .. - | `071b15d28f05ca61` |
| `earnings_calendar_and_reconciliation` | `tradingflow_sqlite_finviz_calendar_and_snapshots` | `prospective_local_receipt` | 6361 | 2026-06-16 .. 2026-11-16 | `f59ca1af512a7010` |
| `earnings_calendar_snapshot` | `yfinance_earnings_csv` | `retrospective_download_timestamp` | 503 | 2026-04-16 .. 2026-09-29 | `ec95d8144e45425a` |
| `earnings_calendar_snapshot` | `yfinance_earnings_csv` | `provider_publication_proxy` | 461 | 2026-07-09 .. 2026-09-29 | `888142c1a74b72a0` |
| `equity_microstructure_quotes` | `alpaca_equity_sip_trades_quotes_status` | `historical_exchange_time_diagnostic` | - | - .. - | `08131c4c948d5512` |
| `exchange_calendar` | `exchange_calendars_xnys` | `authoritative_exchange_schedule` | 5281 | 2006-12-01 .. 2027-12-01 | `9e160bf3f11cccb0` |
| `issuer_earnings_releases` | `alpaca_news_direct_issuer_earnings_parquet` | `provider_publication_proxy` | 2034 | 2019-07-09 20:01:37+00:00 .. 2021-07-07 15:01:02+00:00 | `1049cee1a12b5fe5` |
| `issuer_earnings_releases` | `alpaca_news_direct_issuer_earnings_parquet` | `provider_publication_proxy` | 8053 | 2021-07-12 20:07:25+00:00 .. 2026-07-07 20:29:14+00:00 | `7973664ada4cf85c` |
| `option_quotes` | `derived_non_qualifying_option_summary` | `historical_exchange_time_diagnostic` | 11188 | 2026-05-29 .. 2026-11-18 | `c53bab1a4f30f001` |
| `option_quotes` | `derived_non_qualifying_option_summary` | `historical_exchange_time_diagnostic` | 4309 | 2026-09-30 .. 2026-11-25 | `d4bc0a8af26fa460` |
| `option_quotes` | `derived_non_qualifying_option_summary` | `historical_exchange_time_diagnostic` | 3200 | 2026-11-16 .. 2026-11-20 | `548fc8267a45a4d4` |
| `option_quotes` | `derived_non_qualifying_option_summary` | `historical_exchange_time_diagnostic` | 3451 | 2026-11-23 .. 2026-11-27 | `fe63bf356a99c225` |
| `permanent_issuer_ids` | `sec_cik_identity_relations_parquet` | `historical_exchange_time_diagnostic` | 635 | 2019-07-09 04:00:00+00:00 .. 2026-06-29 04:00:00+00:00 | `507043d1d60d9b17` |
| `sec_earnings_filings` | `sec_edgar_sp500_filings_parquet` | `provider_publication_proxy` | 689467 | 2019-07-09 00:03:37+00:00 .. 2026-07-08 23:56:42+00:00 | `274975f07aafc512` |
| `sec_earnings_filings` | `sec_edgar_8k_item_2_02_parquet` | `historical_exchange_time_diagnostic` | 51908 | 2018-01-02 19:47:26+00:00 .. 2024-05-29 00:06:07+00:00 | `2ac92626e66d6237` |
| `sip_underlying_bars` | `alpaca_sip_daily_bars_parquet` | `historical_exchange_time_diagnostic` | 885371 | 2019-07-09 .. 2026-07-08 | `c2858826bc58fc89` |
| `sip_underlying_bars` | `alpaca_sip_daily_raw_as_traded_units` | `historical_exchange_time_diagnostic` | 564 | 2019-07-09 .. 2024-05-28 | `a96c70eee46e0a4b` |
| `sip_underlying_bars` | `wider_us_raw_close_only_shards` | `historical_exchange_time_diagnostic` | - | 2018-05-29 .. 2024-05-28 | `a4fb1c98f73313da` |
| `tradingflow_evidence_catalog` | `sqlite_evidence_catalog_ro` | `prospective_local_receipt` | - | - .. - | `243b3f951a94d942` |
| `universe_membership` | `sp500_point_in_time_membership_parquet` | `provider_publication_proxy` | 655 | 2019-07-09 04:00:00+00:00 .. 2026-06-29 04:00:00+00:00 | `0e222a234dbfbc60` |
| `universe_membership` | `wider_us_cik_roster_spans_parquet` | `historical_exchange_time_diagnostic` | 3493 | 2016-01-04 .. 2024-05-28 | `b701bdacac98d187` |
| `vix_vix3m` | `cboe_daily_parquet` | `exchange_session_close_date_diagnostic` | 2635 | 2014-01-02 .. 2024-05-28 | `5f3acf3421b46401` |
| `vix_vix3m` | `cboe_daily_csv` | `exchange_session_close_date_diagnostic` | 131 | 2026-05-29 .. 2026-11-27 | `3b66950ff29bf3ff` |
| `vix_vix3m` | `cboe_daily_parquet` | `exchange_session_close_date_diagnostic` | 3180 | 2014-01-02 .. 2026-07-08 | `65ae204c3d16a073` |
