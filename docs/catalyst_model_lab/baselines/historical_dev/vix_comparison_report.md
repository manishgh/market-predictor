# Historical Development Comparison: Arm A (Baseline) vs Arm C (+ VIX Interaction)

- **Schema:** `catalyst_model_lab.historical_vix_comparison.v2` (`w4_status = OPEN_PENDING_REVIEW`)
- **Comparison Report SHA-256:** `886c35fc4a4719d7558112efc1391ae99d0cc255c59693cfa16bc120f2c88fbc`
- **Bound Cohort Report SHA-256:** `a007409becccf754a5041a12e9320c3d88449ccc3d1da8ca49892c114dedb326`
- **OOF Predictions JSONL SHA-256:** `a6d50dc04e159bf4150d254d5c99d33d7403c2f654c6387561448f387ce16232`
- **Causal Decision-Eligible Cohort:** `3230` episodes across `661` active entry sessions (`0` post-entry unvalued)
- **20-Session History Missingness & Train-Fold Imputation:** `111` of `3230` decision-eligible episodes (`3119` complete) lack at least one 20-session trailing feature and are retained via `train_fold_only_median_plus_binary_missingness_indicator` inside each walk-forward fold
- **Out-of-Fold Funded NAV Span:** `2021-07-21 .. 2024-05-28` (`718` XNYS sessions; `10`-session fold embargo + `10`-session terminal maturation tail)

> **Disclaimer:** DEVELOPMENT DIAGNOSTICS ONLY (W4 OPEN). Evaluated on 2019-07-09 .. 2024-05-28 daily raw SIP OHLC bars (missing 09:30-09:35 NY first-5m volume and 09:35-09:40 NY / t+10 SIP NBBO quotes). Cannot establish executable after-cost trading performance.

## 1. Out-of-Fold Prediction & Funded Daily NAV Summary

| Learner | Cost | OOF Rank IC (A -> C) | Unseen-20% Rank IC (A -> C) | Arm A Terminal NAV | Arm C Terminal NAV | SPY B&H NAV | Exp-Matched SPY NAV (A / C) | Swapped Sessions (`C != A`) |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- | ---: |
| `regularized_linear_return` | `20 bps` | `-0.0561 -> -0.0425` | `-0.0916 -> -0.0927` | `1.0086` | `1.0098` | `1.2662` | `1.0314 / 1.0334` | `9` |
| `regularized_linear_return` | `40 bps` | `-0.0561 -> -0.0425` | `-0.0916 -> -0.0927` | `0.9894` | `0.9905` | `1.2662` | `1.0308 / 1.0327` | `9` |
| `shallow_boosted_return` | `20 bps` | `-0.0601 -> -0.0843` | `0.0938 -> -0.0031` | `1.0602` | `1.0354` | `1.2662` | `1.0813 / 1.0837` | `109` |
| `shallow_boosted_return` | `40 bps` | `-0.0601 -> -0.0843` | `0.0938 -> -0.0031` | `1.0332` | `1.0087` | `1.2662` | `1.0796 / 1.0819` | `109` |

## 2. Paired Moving-Block Bootstrap Uncertainty (`20,000` Resamples, `seed = 42`)

| Learner | Cost | Comparison | Mean Diff (bps/d) | 20d SE (bps/d) | 20d 1-Sided 95% LB | 40d SE (bps/d) | 40d 1-Sided 95% LB | Bonferroni LB (`M=8`, 20d / 40d) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `regularized_linear_return` | `20` | `Arm C - Arm A` | `+0.02` | `0.06` | `-0.08` | `0.06` | `-0.08` | `-0.13 / -0.13` |
| `regularized_linear_return` | `20` | `Arm A - SPY` | `-3.71` | `3.28` | `-8.71` | `3.16` | `-8.30` | `-11.26 / -10.60` |
| `regularized_linear_return` | `20` | `Arm C - SPY` | `-3.70` | `3.27` | `-8.68` | `3.13` | `-8.24` | `-11.26 / -10.55` |
| `regularized_linear_return` | `40` | `Arm C - Arm A` | `+0.02` | `0.06` | `-0.08` | `0.06` | `-0.08` | `-0.13 / -0.13` |
| `regularized_linear_return` | `40` | `Arm A - SPY` | `-3.98` | `3.29` | `-8.98` | `3.15` | `-8.56` | `-11.53 / -10.86` |
| `regularized_linear_return` | `40` | `Arm C - SPY` | `-3.96` | `3.28` | `-8.94` | `3.13` | `-8.50` | `-11.52 / -10.81` |
| `shallow_boosted_return` | `20` | `Arm C - Arm A` | `-0.33` | `0.21` | `-0.68` | `0.20` | `-0.69` | `-0.87 / -0.87` |
| `shallow_boosted_return` | `20` | `Arm A - SPY` | `-3.01` | `3.18` | `-7.85` | `3.01` | `-7.49` | `-10.22 / -9.55` |
| `shallow_boosted_return` | `20` | `Arm C - SPY` | `-3.34` | `3.18` | `-8.19` | `3.02` | `-7.85` | `-10.56 / -9.98` |
| `shallow_boosted_return` | `40` | `Arm C - Arm A` | `-0.33` | `0.21` | `-0.69` | `0.20` | `-0.70` | `-0.87 / -0.88` |
| `shallow_boosted_return` | `40` | `Arm A - SPY` | `-3.37` | `3.19` | `-8.21` | `3.02` | `-7.85` | `-10.60 / -9.94` |
| `shallow_boosted_return` | `40` | `Arm C - SPY` | `-3.71` | `3.18` | `-8.57` | `3.03` | `-8.22` | `-10.96 / -10.37` |

## 3. Sample-Size Governance (`prospective_sample_size_locked = false`)

- **Governance Hold:** Hold off on setting prospective B - A sample size from historical C - A estimates: Arm C - Arm A point lift is near zero with negative one-sided 95% lower bounds across both learners, and C - A leaves top-5 holdings unchanged on most sessions, which understates the swap variance of a stock-specific options challenger (Arm B).
- **Descriptive Historical Block SDs (`20 bps` Base Reference, Do Not Extrapolate to `B - A`):**

| Learner | Series | 20d Block SD (bps/d) | 40d Block SD (bps/d) | Conjunctive Block SD (bps/d) |
| --- | --- | ---: | ---: | ---: |
| `regularized_linear_return` | Historical `Arm C - Arm A` *(low swap rate)* | `1.60` | `1.60` | `1.60` |
| `regularized_linear_return` | Historical `Arm C - SPY` *(includes cash weight)* | `87.75` | `83.97` | `87.75` |
| `shallow_boosted_return` | Historical `Arm C - Arm A` *(low swap rate)* | `5.61` | `5.39` | `5.61` |
| `shallow_boosted_return` | Historical `Arm C - SPY` *(includes cash weight)* | `85.13` | `80.87` | `85.13` |
