# Historical S&P 500 Overnight Form 8-K Item 2.02 Cohort Reconciliation (`2019-07-09 .. 2024-05-28`)

- **Schema:** `catalyst_model_lab.historical_dev_cohort.v2`
- **Report SHA-256:** `a007409becccf754a5041a12e9320c3d88449ccc3d1da8ca49892c114dedb326`
- **Episodes JSONL SHA-256:** `f1a7756338f564456484d0252e4a84d3e906edc46512bc691a3d506ef1d09479`
- **Scope Notice:** DEVELOPMENT DIAGNOSTIC ONLY (2019-07-09 .. 2024-05-28). Uses raw daily SIP OHLC bars with reconciled stock and ETF corporate actions; cannot establish executable after-cost returns.

## 1. Reproduction of the `3,545` Candidate Episodes Across `696` Entry Sessions

| Upstream Funnel Stage | Count | Notes |
| --- | ---: | --- |
| `wider_8k_events.parquet` total rows | `159528` | `2018-01-02 .. 2024-05-29` wider US 8-K universe |
| Item `2.02` rows (`2019-07-09 .. 2024-05-28`) | `39760` | Out of `51908` all-date Item 2.02 rows |
| S&P 500 PIT overnight Item `2.02` filing rows | `3609` | Verified CIK + S&P 500 PIT span + overnight on `wider_8k` clock + `avail <= cutoff` |
| Deduplicated `(sec_cik, entry_session_date)` episodes | `3585` | Across `700` XNYS entry sessions |
| Less missing `swing_initial_fit_raw_share_daily` stock unit | `-40` | (`-0` missing prior-session VIX/VIX3M) |
| **Reproduced Candidate Cohort** | **`3545`** | **Across `696` XNYS entry sessions** |

## 2. Sequential Exclusion Waterfall (`3,545` Candidates -> Causal Decision-Eligible & Valued Cohort)

| Step | Check | Surviving Episodes | Entry Sessions | Dropped at Step |
| --- | --- | ---: | ---: | ---: |
| `0_reported_candidate_episodes` | Reported S&P 500 PIT overnight 8-K Item 2.02 candidates with raw SIP unit & prior VIX/VIX3M | `3545` | `696` | `0` |
| `1_identity_and_membership_span_through_cutoff` | Permanent SEC CIK & S&P 500 PIT membership active across [first_public_release_utc, decision_cutoff_utc] | `3545` | `696` | `0` |
| `2_sec_corrected_acceptance_clock_overnight` | SEC 8-K genuinely accepted in [prior_close_utc, entry_open_utc) & available <= cutoff on per-issuer corrected clock | `3435` | `684` | `110` |
| `3a_exclude_verified_pre_close_public_releases` | Exclude overnight 8-Ks with a verified timestamped public release before prior_session_close_utc (wire or earlier 8-K) | `3316` | `672` | `119` |
| `3b_exclude_unverified_earlier_report_dates` | Exclude overnight 8-Ks whose untimestamped report_date precedes prior_session_date without an overnight release wire | `3241` | `666` | `75` |
| `4_causal_decision_time_eligibility` | Causal 09:35 NY gate: overnight corporate actions reconciled + decision-time bars/VIX + predeclared schedule <= 2024-05-13 | `3230` | `661` | `11` |
| `5_post_entry_10d_outcome_valuation_supervision_only` | Post-entry 10-session exit bars & holding corporate actions valued (supervision/audit only; NEVER filters portfolio selection) | `3230` | `661` | `0` |

## 3. Separate Breakdown: Verified Pre-Close Releases vs Untimestamped Earlier `report_date` Rows

| Timing / Release Classification | Episode Count |
| --- | ---: |
| `timing_status = excluded_pre_close_public_release` | `119` |
| `timing_status = excluded_sec_clock_not_overnight` | `110` |
| `timing_status = excluded_unverified_earlier_report_date` | `75` |
| `timing_status = valid_overnight_8k_only` | `2048` |
| `timing_status = valid_overnight_wire_and_8k` | `1193` |
| `  ↳ pre_close_release_flag = earlier_pre_close_8k_item_2_02` | `94` |
| `  ↳ pre_close_release_flag = pre_close_public_wire_headline` | `25` |
| `  ↳ earlier_report_date_flag = post_report_sessions_precede_sec_confirmed_by_overnight_wire` | `56` |
| `  ↳ earlier_report_date_flag = post_report_sessions_precede_sec_without_overnight_wire` | `75` |

## 4. Disjoint Failure Combinations (Exact Partition of `3,545` Candidates)

| Disjoint Outcome / Exclusion Combination | Episode Count | % of `3,545` |
| --- | ---: | ---: |
| `SURVIVES_ALL_CHECKS` | `3230` | `91.11%` |
| `Timing(sec_clock_intraday_pre_close)` | `110` | `3.10%` |
| `VerifiedPreClosePublic(earlier_pre_close_8k_item_2_02)` | `94` | `2.65%` |
| `UnverifiedEarlierReportDate(post_report_sessions_precede_sec_without_overnight_wire)` | `75` | `2.12%` |
| `VerifiedPreClosePublic(pre_close_public_wire_headline)` | `25` | `0.71%` |
| `DecisionScheduleOrPrice(excluded_unmatured_terminal_10d_tail)` | `11` | `0.31%` |

## 5. Causal Decision-Eligible Cohort Breadth (`Arm A` & `Arm C` Common Selection Cohort)

- **Causal Decision-Eligible Episodes (`09:35 NY`):** `3230` across `661` active entry sessions (`0` post-entry unvalued)
- **20-Session Trailing Feature Warmup & Imputation Disclosure:** `111` of `3230` decision-eligible episodes (`3119` complete) are missing at least one 20-session trailing feature (`log_trailing_dollar_volume_20d`, `realized_vol_20d`, `prior_return_20d_vs_spy`, e.g., initial July–August 2019 archive start or newly listed constituents). Policy: Retained in causal decision_eligible pool (zero warmup survivor filtering); imputed per walk-forward fold using matured train-fold feature medians plus binary missingness indicators.
- **Fully Valued 10-Session Outcome Episodes:** `3230` across `661` active entry sessions
- **Sessions with `>= 5` Decision-Eligible Stocks:** `233` sessions (`428` sessions with `1..4` candidates; `560` zero-candidate decision sessions)
- **Coincident Overnight Wire + 8-K:** `1186`; **Overnight 8-K Only:** `2044`
- **Survivors with Reconciled Cash-Dividend / Split / Spin-Off / Reorg Adjustments:** `614`
- **Secondary 20% Unseen-Issuer Holdout Episodes:** `576`
