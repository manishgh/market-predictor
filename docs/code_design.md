# Code map

What each package does, and the few design choices that are easy to break.

| Package | Job |
|---|---|
| `core/` | Exchange calendar, run-config schemas, errors, memory guard |
| `evidence/` | File hashes, atomic writes, path safety, the trial log |
| `sources/` | One client per data provider. No project logic |
| `collection/` | Download jobs: `free_feeds/` (nightly, including SEC), and one-off downloads for the judge: `quote_spreads.py` (real bid/ask at the open and at noon), `noon_prices.py`, `merger_payouts.py`, `later_years.py` (prices, tickers and filings after 2024-05-28), `short_interest_history.py` (every FINRA report from 2018 to May 2024) and `index_companies.py` (prices of S&P 500 companies before they joined and after they left) |
| `canonical/` | Normal form of saved bars, with quality audits, used by the midnight collector |
| `swing/datasets/` | Midnight raw archive of S&P 500 bars, news and SEC filings |
| `universe/` | Which companies count as US operating stocks, sectors, dated exclusions and identity fixes |
| `catalysts/` | News headline rules and SEC filing signals |
| `features/` | Point-in-time numbers: technical, fundamentals, macro, short interest, the live SEC store. No model fitting |
| `modeling/` | The model class, bundle hash checks, merger settlement ledger |
| `cohorts/training/` | Loads the history panel and builds the mid-cap inputs |
| `cohorts/shadow/` | The nightly live score, the S&P 500 momentum picks (`live_index_momentum.py`) and the snapshot files |
| `cohorts/outlook/` | Display-only outlook per stock: size of the next earnings move, and the range of the next 21 sessions |
| `evaluation/` | The only strategy judge: `inputs.py` loads, `strategies.py` lists what is judged, `signals.py` scores, `simulator.py` runs one account, `judge.py` compares it with SPY and all mid-caps, `reports.py` saves the run |
| `research_api/`, `api.py` | Read-only `/v1/` API |

`tests/test_import_boundaries.py` lists which package may import which, and checks that the API starts without ML libraries.

## Choices to keep

- **One builder for history and live.** `cohorts/training/midcap_inputs.py` builds the inputs for both the judge and the nightly score, so a live score cannot drift from what was tested.
- **Row r-1 decides, row r trades.** In `evaluation/simulator.py` scores, the market-stress flag, stops, bad filings and trading costs all come from the previous close. This is what removed the old macro look-ahead.
- **Late, never early.** EDGAR's acceptance label is New York time for some filings and UTC for others. `safe_available_at` reads it as New York time, which can only be late.
- **Stop on stale data.** `stale_input_problems` in `cohorts/shadow/live_scorer.py` lists every reason a night must not be scored.
- **The S&P 500 list is the fund's own.** Every night `sources/spy_holdings.py` reads what SPY holds. `universe/index_members.py` refuses a list older than the previous session.
- **One momentum score.** `features/technical/index_momentum.py` serves the judge and the nightly run.
- **Missing is not zero.** A company that SEC was never asked about has unknown filing signals, not "no bad filings".
- **Takeovers are paid out when the payout is known, never earlier.** In `evaluation/settlements.py` an SEC document or the broker's record gives amount and date. If only the company's 8-K proves the deal, the last traded price is used from the first open after that filing, and the exit counts as undocumented. With no evidence the holding is marked down 30% and stays frozen: it never becomes cash. All mid-caps, the benchmark, are treated the same way.
- **Quotes only price an order.** `Market.quoted_half_spread` is read on the day of the order. Which stocks may be chosen depends only on estimates from earlier days.
- **A run is never overwritten.** `data/reports/strategy_judging/runs/<time>_<purpose>_<code hash>/` holds the report, every order, payout and daily value, and the hashes of code, settings and inputs.
- **Memory.** `cohorts/training/panel_sector_enrichment.py` keeps SEC facts compressed (`compressed_issuer_facts.py`). The full history build peaks near 4.75 GB of working memory.

## Files over 400 lines

`catalysts/sec_filings/collection.py`, `swing/datasets/sec_incremental.py` and `sources/sec.py` belong to the midnight SEC archive, whose saved receipts depend on their exact format. `research_api/three_cohort_service.py` is one service class.
