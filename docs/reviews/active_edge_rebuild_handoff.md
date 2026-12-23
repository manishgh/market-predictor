# Handoff

## December 22, 2026: new judge, live SEC data, retrain paused

- **State.** All work up to 23 December, including the rewrite, was committed and pushed to `main` on that day at the owner's request. The uncommitted edits that were there before the rewrite are saved in `data/runtime/before_2026-12-22_rewrite.patch` (apply on `becf822`).
- **Packages.** On 23 December `certifi`, `cryptography`, `PyJWT` and `urllib3` were updated because the audit found 22 known vulnerabilities. `cryptography` stays below 51, because the installed `msal` does not accept 51.
- **Retrain: PAUSED.** The planned clean retrain would repeat the old test on a single start day, so it cannot answer whether the model works. Do not run it. The compressed SEC facts that were made for it are kept, because the judge uses them.
- **Judge result.** `python -m market_predictor.evaluation`, all 21 start days, scores from past data only, $50,000 account, real opening quotes for more than 99.9% of orders, $1 per order plus half the bid-ask spread and market impact, to 2024-05-28. Report: `data/reports/strategy_judging/`.

  | Strategy | From | Median return | Worst to best | SPY | All mid-caps equally | Starts beating SPY | Alpha vs SPY per year (t) | Alpha vs SPY and mid-caps (t) | Worst drawdown |
  |---|---|---|---|---|---|---|---|---|---|
  | Price and quality rank only | 2018-05-29 | +23% | -9% to +62% | +111% | +30% | 0 of 21 | -9.8% (-2.40) | -3.6% (-1.05) | -46% |
  | Current live model, refitted each quarter | 2019-05-30 | +44% | -2% to +134% | +98% | +38% | 2 of 21 | -6.5% (-1.45) | -0.8% (-0.21) | -46% |
  | Fundamentals average | 2018-05-29 | +57% | +31% to +80% | +111% | +30% | 0 of 21 | -4.7% (-0.94) | +1.1% (+0.23) | -48% |

- **Reading it.** All three lost to SPY. The earlier good result for fundamentals (+91%, 16 of 21) came from starting in July 2020. Owning every eligible mid-cap returned +30% against +111% for SPY, so a stock picker in this universe starts far behind SPY.
- **Cost.** Half the bid-ask spread in the first minutes after the open is about 30 basis points (the old daily-price estimate said 8). In a sample of 300 orders the average fell from 36 to 20 basis points at 9:45. After a new strategy is added, run the judge, then `python -m market_predictor.collection.quote_spreads`, then the judge again.
- **Live data.** The old SEC folders had moved, so the live score saw no filings and no fundamentals. `collection/free_feeds/sec_live_collector.py` now checks every company of at least $1.5B each night. The score stops, saves nothing and says why when an input is stale. Its first real download ran on 22 December and passed.
- **Shadow clock restarted.** All snapshots up to 2026-12-21 were made without SEC data. They were moved, not deleted, to `data/research/research_lane/three_cohort_shadow/_superseded_2026-12-22_no_live_sec_data/`. The new test starts with the first snapshot recorded after this change. Its first 21-session result is due 21 sessions later.
- **Retired.** S&P 500 momentum and earnings models, their API cohorts, and news as a reason to buy. The saved bundle `three_cohort_v1` (manifest `93caf87c4268cbbdb1ce4314f1bf3c39b99984f76139499578931b18b924d4a5`) is unchanged; only its mid-cap model is read. `trading_flow` was not touched; its S&P 500 and earnings paper sleeves get no new picks from this API. A sleeve without a signal also skips its signal-based sell rules (`CohortPaperExecutionEngine.ProcessSleeveAsync` returns first); only the stop-loss check runs. The owner decided on 22 December to leave the open paper positions as they are.
- **By hand.** The S&P 500 list used to leave out large companies was last saved on 2026-12-09. Save a new one under `data/research/research_lane/live_cohort_authorities/sp500_observed/` after index changes.
- **Memory.** One limit only: total system RAM strictly below 90% (`core/runtime_memory.py`, `core/system_memory.py`). The per-process limits of 4 and 5 GiB are gone; `/v1/metrics` still reports process memory but never stops work.
- **Sealed period.** No test here read a price after 2024-05-28. Keep it that way until one strategy passes the judge.

## Plan: working data, then a better model, then `trading_flow`

Work top to bottom. A step starts only when the gate before it is met.

**Step 1. Live data works.**
1. Done 22 December: real download of 2,138 of 2,139 companies in 11 minutes. For 71 companies SEC has not published the numbers of their latest report for over a week. They are now counted apart, keep their older numbers, and do not stop the night.
2. Done 22 December: live and historical features were equal on 2024-05-28 for all 17 features (52 eligible companies out of 162). Live no longer counts filing forms that the saved history never collected (424B3, amendments, F-3).
3. Done 22 December: short interest was cut off at 5,000 rows, so every nightly file ended at the symbol DAKT. The collector now reads all pages (22,555 symbols on the real feed).
4. Done 22 December: a full scoring run into a scratch folder scored 478 mid-caps. Earnings surprise was known for 97%, revenue acceleration for 90%, gross-margin change for 65%.
5. *Gate, open:* three nights in a row save a snapshot, at least 98% of companies are checked, and most scored stocks have earnings, margin and revenue features. The first night is 23 December, 22:45.

**Step 2. A judge that can recognise an edge.** Done 22 December.
1. Real quotes at the open and at noon for 98% to 100% of the simulated orders: `opening_quote_spreads.parquet` and `noon_quote_spreads.parquet` in `data/reports/strategy_judging/`, with quartiles, counts and first and last quote time.
2. The report also shows the result against SPY plus all mid-caps, the worst drawdown, exits without a price, and how many ideas have been tried.
3. The test starts on 2018-05-29, six years instead of 3.9. With six years t = 3 needs an information ratio of about 1.2. A 2017 start is not possible: of 114 companies that delisted in 2016 and 2017 only 3 are in the saved selection, and unadjusted prices start on 2018-05-29.
4. The saved short-interest history listed 1,108 symbols and missed more of the companies that later delisted. `collection/short_interest_history.py` replaced it with FINRA's full reports from 2018 to May 2024.
5. A company that only changes its SEC number (AAN, AZPN, ECA, QDEL) is no longer booked as a 30% loss. The unproven exits are traced in "Why the old result disappeared", point 5.
6. *Gate met:* the same command gave the same result twice.

**Step 3. Improve the signal.** No machine learning. At most eight experiments, all on 2018-05-29 to 2024-05-28 with real opening quotes. This list was written on 22 December, before any of them had been run. Do not change a rule after seeing its result.

| # | Experiment | Rule |
|---|---|---|
| 1 | `gross_profit_to_assets` | Twelve-month gross profit / total assets, high is good |
| 2 | `net_share_issuance` | Change in share count over a year, low is good |
| 3 | `asset_growth` | Change in total assets over a year, low is good |
| 4 | `accruals` | (Twelve-month net income - operating cash flow) / total assets, low is good |
| 5 | `combined_measures` | Equal average of all four; at least half must be known. The first version kept only those with a positive result over the whole period, which picks winners with hindsight. Changed on 22 December before it was run |
| 6 | `combined_measures_25` | Number 5 with 25 names, held until rank 100, orders from $1,500 (25 names do not fit $50,000 with $3,000 orders) |
| 7 | `current_model_noon`, `fundamentals_noon`, `combined_measures_noon` | Same decisions, but every order (SPY too) is filled at 12:00 New York time instead of the open: volume-weighted price of the first five-minute bar from 12:00, latest 12:20, and the spread measured from 12:00 |
| 8 | `model_and_fundamentals` | Equal average of two ranks among eligible mid-caps: the live model's score and the `fundamentals` score. Both must be known. Same account rules as the baseline, traded at noon, from 2019-05-30 because the model needs a year of past trades |
| 9 | `fundamentals_cash` | Owner's rule: ranked mid-caps or cash, never SPY. Number 7's `fundamentals_noon`, but all stocks are sold the session after the market-stress rule triggers, on any day, and bought again at the next 21-session date without stress. Cash earns nothing |
| 10 | `fundamentals_cash_or_strong_spy` | As 9, but unused cash goes into SPY while there is no stress and SPY closed above its 200-session average. That average stands in for "SPY fundamentals are strong", because no dated S&P 500 earnings history is saved |
| 11 | `current_model_cash` | As 9, with the live model's score |
| 12 | `fundamentals_midcaps_only` | Number 7 without SPY and without the market-stress rule: always in the ranked mid-caps, small remainders in cash. Asked for by the owner, written at 20:17 before it was run |

Numbers 9 to 11 were added by the owner on 22 December and written here at 20:11, before they were run. They follow the "Mid-Cap + Pure Cash" run of 14 December (+158%, maximum drawdown 14.5%), which used one start day, a 0.05% cost and scores trained on later years. The stress rule was itself chosen on these years, so a smaller drawdown here is partly built in.

- Every measure is ranked inside its sector among eligible mid-caps. A sector with fewer than five known values gives no rank.
- The rank is `(position - 0.5) / count`, so the best of five stocks does not tie with the best of eighty.
- Numbers 1 to 4 use the 15 names, rank-50 holding rule and costs of the baseline.
- News, short interest and accounting warnings may only block a stock.
- Number 7 was added on 22 December at the owner's request, before the results of 1 to 4 were read. Reason: mid-cap spreads are several times wider just after the open than at noon. It is one experiment on timing, so its rule is: trade at noon from then on if alpha against SPY plus all mid-caps is higher at noon for at least two of the three. Each strategy must still pass the judge by itself.
- *Result, 22 December (`runs/20261222T182954Z_selection_f81c4e0a`):* nothing passes. Median return over 21 start days with SPY at +111% and all mid-caps at +47% (from 2019-05-30, for the model: +98% and +52%):

| Strategy | Open | Noon | Noon alpha against SPY plus mid-caps (t) |
|---|---|---|---|
| `current_model` | +53% | +105% | +5.1% a year (1.35) |
| `fundamentals` | +97% | +112% | +5.4% (1.14) |
| `combined_measures` | +54% | +69% | +2.6% (0.75) |
| `combined_measures_25` | +54% | not run | |
| `asset_growth`, `accruals`, `net_share_issuance`, `gross_profit_to_assets` | +69%, +56%, +27%, +12% | not run | |

- Number 7 met its rule: noon was better for three of three. Tests trade at noon from here on. The live side has not changed.
- 33 different ideas have been tried on this period, so a t-value near 1 means nothing. Number 8 was written on 22 December at 19:35, before it was run. Reason: of all scores, these two picked best before costs. That choice uses the same period, so a good result would be weak evidence; it is judged by the same gate, with nothing tuned afterwards.
- *Result of number 8 (`runs/20261222T183743Z_selection_d016941d`):* it does not pass. Median +117% against SPY +98%, ahead of SPY from 18 of 21 start days, but alpha against SPY has t 0.61 (3 needed) and against SPY plus mid-caps 1.57 (2 needed), and 18 exits have no documented amount.
- Beside its parts from the same first day (`runs/20261222T183837Z_reconciliation_d016941d`), all at noon: `fundamentals` +150%, both together +117%, `current_model` +105%. **The fitted model makes the simple score worse.** From its own first day, 2018-05-29, `fundamentals` gives +112% against SPY +111%, so the later start flatters it and must not be chosen for that reason.
- *Result of numbers 9 to 12 (`runs/20261222T191508Z_selection_661e67df`, number 12 `runs/20261222T191856Z_selection_f86fd5d2`):* none passes. `fundamentals_noon` is number 7, for comparison.

| Strategy | Median return | SPY | Starts beating SPY | Maximum drawdown, median and worst | Average stocks / SPY / cash |
|---|---|---|---|---|---|
| `fundamentals_noon` | +112% | +111% | 11 of 21 | 36% / 39% | 79% / 21% / 1% |
| `fundamentals_cash` | +65% | +111% | 2 of 21 | 29% / 38% | 66% / 0% / 34% |
| `fundamentals_cash_or_strong_spy` | +117% | +111% | 13 of 21 | 29% / 37% | 66% / 18% / 16% |
| `fundamentals_midcaps_only` | +122% | +111% | 12 of 21 | 33% / 37% | 88% / 0% / 12% |
| `current_model_cash`, from 2019-05-30 | +50% | +98% | 2 of 21 | 28% / 48% | 68% / 0% / 32% |

- Selling on stress cut the 2020 drawdown from 35% to 14%. It did not help in 2022 (29% against 26%): that fall was slow and the stress rule was on for only 11 sessions.
- The 14.5% drawdown of 14 December does not hold: over 21 start days the live model with cash fell between 17% and 48%.
- Holding only cash gives up too much return. Cash in stress, and SPY only above its 200-session average, had the smallest drawdown for its return, but alpha against SPY has t 1.25 (3 needed). Mid-caps only, with neither SPY nor the stress rule, returned slightly more and is simpler (t 0.64). The two are too close to separate on these years.
- **Conclusion: twelve experiments are used and nothing passed. No edge is shown.** Step 4 stays closed.
- *Gate:* the judge passes. If nothing passes after eight experiments, stop, report that no edge was found, and use SPY as the default holding.

**One-time check on May 2024 to July 2026.** Approved by the owner on December 22. Written before any result was seen.
- Decisions from 2024-05-29 to 2026-07-08, all 21 start days, $50,000, noon prices, real quotes, normal costs. The model trains only on trades already closed; earlier years are training only.
- Four strategies, no others, no changed settings: `fundamentals_midcaps_only`, `fundamentals_cash_or_strong_spy`, `current_model_noon`, and `sp500_momentum` for comparison.
- `sp500_momentum` is the retired rule in the same account: S&P 500 members ranked by the average rank of 126-session return, 252-session return and closeness to the 252-session high. Buys from the top 15% above their 50- and 200-session averages, holds while in the top 35%, unused money in SPY. No stop loss, no news exit, no VIX exit. It rebalances every 21 sessions; the retired test looked every day.
- Compared with SPY and with owning every eligible stock. Companies whose prices cannot be joined to the saved history on 2024-05-28 are left out of both, and counted.
- One look. After it, these years cannot choose between mid-cap strategies. A good result is a check, not proof; a bad one stops the strategy.

Result, December 23, run `20261222T233501Z_reserved_period_42b27390` (real quotes for all but 9 of 17,131 order days, no undocumented payout, median of 21 starts):

| Strategy | Return | Worst to best | SPY | Starts beating SPY / all eligible | Drawdown median / worst | Alpha against SPY, t |
|---|---|---|---|---|---|---|
| `fundamentals_midcaps_only` | +31% | +4% to +57% | +41% | 4 / 7 | 22% / 25% | 0.12 |
| `fundamentals_cash_or_strong_spy` | +21% | +8% to +54% | +41% | 3 / 5 | 17% / 22% | 0.20 |
| `current_model_noon` | +49% | +24% to +106% | +41% | 13 / 16 | 28% / 35% | 0.15 |
| `sp500_momentum` | +108% | +61% to +152% | +41% | 21 / 21 | 23% / 28% | 1.56 |

- All eligible mid-caps returned +35%, SPY's drawdown was 19%. None passes.
- Both fundamentals versions lost to SPY and to owning every mid-cap. By the rule above they stop.
- The live model was slightly ahead of SPY with a deeper drawdown. That is within luck, and it does not beat SPY at 0.25% cost per side (+42%, alpha negative).
- Momentum made about half of its profit in Western Digital, Micron and Seagate, and most of its lead in 2026 (+57% against +10%). In the same judge from 2018-05-29 it returned +76% against +111% for SPY, ahead on 0 of 21 starts, drawdown 39% (44% worst). It stays retired.
- Left out of these years: 58 companies without a saved price on 2024-05-28 (most were bought before; Vertiv is a gap in the first collection), Fiserv, and 9 doubtful ones. Companies listed after May 2024 are missing. About 455 of 487 S&P 500 members are covered.
- Found on the way: Fiserv's prices are saved under Expro's company number and counted as a mid-cap on 664 days before May 2024. It is left out after that date; the 2018 to 2024 results still contain it.

**Step 4. Train.** Only for a signal that passed Step 3.
1. Fit a simple ridge model on the same measures, refitted each quarter on closed trades only. Keep it only if it beats the equal average in the judge.
2. Split training into saved stages, so a stop never loses the whole run and memory stays under the 90% limit.
3. Look at the 2024 to 2026 period once, as a check and not as proof: it was opened on 21 November for S&P 500 and SPY mixes (`evaluate-sealed-holdout-2024-2026` in the trial log). It was also read for S&P 500 momentum, trades after earnings and the mid-cap short-interest limit, so it is not unseen for the mid-cap rules either. Done on December 23, see the check above; it is used up for mid-cap rankings.
4. Save one verified bundle and run it as a nightly shadow. The first 21-session result arrives 21 sessions later. A few months of shadow can expose faults but cannot prove an edge.
5. *Gate:* the shadow has no data faults, live scores equal a historical rebuild of the same day, and the owner approves.

**Step 5. Connect the new prediction API to `trading_flow`.** Last.
1. *Done on 23 December:* `POST /v1/research/predictions` answers four predictions for any list of stocks, or the reason why there is none, with the date of the data. Display only. See "Outlook models" below.
2. *Done on 23 December, at the owner's request:* `trading_flow` shows these predictions on Earnings, Desk and Stock groups. No order code reads them. The site was installed with trading off. The Windows task `MarketPredictorApiServer` starts this API at sign-in, on this PC only (`scripts/install_api_server_task.ps1`).
3. Open: `trading_flow`'s test of the saved sample answer fails, because `tests/fixtures/contracts/swing_prediction_response.json` was removed here. Its test and copy need removing there.
4. In `trading_flow`: remove the retired S&P 500 and earnings cohorts, and make sell rules run even when no new signal arrives.
5. Contract tests on both sides, then dry run, then paper orders after the owner approves.

**Not planned until a step above asks for it:** the paused full retrain, S&P 500 momentum, news as a buy reason, and new model types.

## Why the old result disappeared

Reports: `runs/20261222T182304Z_reconciliation_f81c4e0a` (companies as first collected) and `runs/20261222T182632Z_reconciliation_f81c4e0a` (index companies added). Settings: `configs/runs/reconcile_original_model.toml`. All from 2019-05-30, 21 start days, past data only. Runs marked `a78d2733` used estimated spreads and are superseded.

| Original pooled model, median return | First companies | Index companies added |
|---|---|---|
| No costs | +92% | +108% |
| Real costs at the open (0.31% and 0.29% per side) | +42% | +53% |
| Old cost of 0.05% and old account rules | +92% | +103% |
| Real costs at noon (0.10%) | +81% | +96% |
| SPY / all mid-caps | +98% / +38% | +98% / +52% |

1. **Spread at the open is the main cause.** Same stock, same day: median half-spread 0.245% after 9:31 and 0.056% after noon.
2. **The S&P 500 training rows did not help.** They were dropped without evidence, but mid-cap rows alone gave +47% and +55%, against +42% and +53% with them. Training every 5 instead of 21 sessions changed little.
3. **Training on the future added some.** At the old cost and rules: +100% with future-trained scores, +92% with past-only scores.
4. **One start day misleads.** The quoted lift of 1.1% per 21 sessions came from 46 dates. Over every decision day it is 0.43% (t 1.6), and by start day from -0.06% to +0.70%. Against SPY it is zero.
5. **Unproven exits:** AVP, PRAH and TERP were bought out; the 8-K proves it, the amount is the last traded price. GMS has no prices after 2024-05-10, so it stays marked down 30%. All count as undocumented and block a pass.
6. **Account rules, minimum order, stop price and short-interest history** each moved the result by a few points on the first companies. With index companies added, the first short-interest download costs 6 points, because it does not know them.
7. **A gap nobody had listed:** the saved history had no prices for S&P 500 companies before they joined or after they left. `commands/index_companies.py` filled 134 tickers. 19 of 2,017 companies are left out for missing prices. Still missing: companies with several share classes that joined later (for example DASH, TTD, CVNA).
8. **Noon is possible for these order sizes:** the median order is 2% of the dollars traded in the noon five-minute bar, but 20% of orders exceed 5% of it.

Step 1.5: the count of three nights starts on 23 December. The night of 22 December does not count: it used the S&P 500 list of 9 December and scored Cheniere Energy (LNG), which had joined the index on 21 December. That snapshot is kept but must not be used as evidence.

Changed on 23 December, agreed by the owner, before the 22:45 run:
- **S&P 500 list.** The nightly collection saves SPY's holdings file (`sp500_members`). A list older than the previous session, or missing, stops the night. The old list and its readers are no longer used.
- **Momentum picks.** Each snapshot also holds `sp500_momentum.parquet`: every S&P 500 company with its score, whether it may be bought, only kept, or is sold at the next rebalance, and the 15 picks. Research-only, no orders, nothing sent to `trading_flow`. They replace the `fundamentals` picks, which failed the one-time check.
- **Share classes.** Stocks written with a class, such as MOG-A and BRK-B, had no live prices or news because Alpaca writes them with a dot. They now arrive. A mid-cap is also left out when another share class of the same company is in the S&P 500 (BRK-A, because of BRK-B). Momentum counts a company with two listed classes once, as the judge does.
- **Checked:** on all 21 start days the nightly code picks exactly what the judge bought.
- The question the picks answer: does the lead of 2026 continue on new data, and beyond Western Digital, Micron and Seagate? Compare with SPY.

- **Outlook step.** After the snapshot is saved, the nightly script runs `commands.stock_outlook` (about 40 to 90 seconds). If it stops, the snapshot and the exit code stay as they were. The matrix building of the mid-cap score moved to `cohorts/shadow/live_panel.py`, shared by both.

## Outlook models

Asked for by the owner on 23 December: a prediction to look at for any stock, not to trade on. Code in `cohorts/outlook/`, models in `data/research/research_lane/models/stock_outlook/`, one folder per night in `data/research/research_lane/stock_outlook/`. Prices and past reports only; no news yet.

Each year 2020 to July 2026 was predicted by models that had seen earlier years only (`commands.train_stock_outlook`):

| Prediction | Result | Reading |
|---|---|---|
| Size of the earnings move, 39,142 reports | Rank correlation 0.39, against 0.36 for the average of the last four reports; 58% landed in the 60% range | Useful, a little better than the past average |
| Direction of the earnings move | 0.509, where 0.5 is a coin toss | None |
| Range of the next 21 sessions against SPY, 498,807 predictions | 76% landed in the 80% range; only 67% to 70% in 2020 and 2026 | Useful, too narrow in wild markets |
| Which stocks beat SPY | Daily rank correlation 0.017 (t 1.2); separation 0.503 | None |

Two setups of the general model were measured: up or down from prices and SEC filings, and the rank within the day from prices only, which is the one in use. Neither could tell which stocks beat SPY. Do not tune it further on these years. New information, such as news for all stocks, is needed first.

Exact next checkpoint: read the logs of 23, 24 and 28 December in `data/runtime/shadow_logs/`. A failed night restarts the count. Change neither the nightly code nor its settings before then.

Older history: `git show becf822:docs/reviews/active_edge_rebuild_handoff.md`.
