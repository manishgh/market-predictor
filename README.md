# Market Predictor

A research engine for **buying US mid-cap stocks and holding them for about 21 trading days**. Each night it collects free data, scores the eligible mid-caps with a saved model, and stores one snapshot before the next market open. It also contains one honest judge for testing strategies on past data.

It never places orders. `trading_flow` (C#) owns orders, positions and risk, and reads this project through the `/v1/` API. Everything here is `research_only = true` and `actionable = false`.

**No strategy has passed the test yet.** See the latest numbers in [the handoff](docs/reviews/active_edge_rebuild_handoff.md).

## How it fits together

```mermaid
flowchart LR
    F["Nightly collectors<br/>FRED, ETFs, VIX, FINRA, Finviz, SEC"] --> S["Live score<br/>stops if any input is stale"]
    A["Alpaca prices and news"] --> S
    M["Saved mid-cap model<br/>(hash-checked)"] --> S
    S --> L["One snapshot per night"] --> P["/v1/ API"] --> T["trading_flow"]
    H["Saved history to 2024-05-28"] --> J["Judge: 21 start days,<br/>past-only scores, real costs"]
```

## Set up

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --require-hashes --no-deps -r requirements\development.lock
.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
Copy-Item .env.example .env   # then fill in the keys
```

## Commands

| What | Command (`.venv\Scripts\python.exe -m ...`) | Settings |
|---|---|---|
| Collect tonight's data | `market_predictor.collection.free_feeds` | `configs/runs/free_data_collectors.toml` |
| Score tonight | `market_predictor.commands.live_shadow` | `configs/runs/midcap_liquid.toml`, `shadow_daily.toml`, `exclusions.toml` |
| Save tonight's outlook for any liquid stock (API display only) | `market_predictor.commands.stock_outlook` | needs the saved outlook models |
| Check and fit the outlook models | `market_predictor.commands.train_stock_outlook` | about once a quarter |
| Judge the strategies | `market_predictor.evaluation` | `configs/runs/judge_strategies.toml` |
| One-time check on May 2024 to July 2026 (same four strategies only) | `market_predictor.evaluation` | `--config configs/runs/check_reserved_period.toml` |
| Repeat the 14 December model with past data only | `market_predictor.evaluation` | `--config configs/runs/reconcile_original_model.toml` |
| Download real bid/ask for the judge | `market_predictor.collection.quote_spreads` | reads `simulated_orders.parquet` |
| Download noon prices, merger payouts, missing index companies | `market_predictor.collection.noon_prices`, `market_predictor.collection.merger_payouts`, `market_predictor.commands.index_companies` | once each |
| Continue the universe from 2024-05-29 to 2026-07-08 | `market_predictor.commands.later_years` | once; needs the files above |
| Download all short-interest reports of the test period | `market_predictor.collection.short_interest_history` | once; about 5 minutes |

`scripts\run_nightly_live_shadow.ps1` runs the first three in order. If the outlook stops, the score before it stays valid. `scripts\run_swing_data_collection.ps1` adds the day's S&P 500 bars, news and SEC filings to the raw archive. `scripts\start_api_server.ps1` starts the API, and `scripts\install_api_server_task.ps1` makes Windows do that at sign-in ([reference](docs/research_api.md)).

The live score prints `STOPPED: <reason>` and exits with code 2 when an input is stale. Nothing is saved for that night, and a missed night cannot be filled in later.

## How a strategy is judged

- $50,000 account, 15 stocks, every order at least $3,000, rebalanced every 21 sessions, on **all 21 possible start days**.
- A score for a day uses only trades that had already closed by that day.
- Cost of each buy and each sell: broker fee ($1 for eToro; set `fee_per_order_usd = 0.0` for Alpaca) + half the bid-ask spread + market impact.
- To pass, a strategy must beat SPY and the average mid-cap on two thirds of the start days, with an alpha t-value of at least 3 against SPY and 2 against SPY and mid-caps together, and stay positive at 0.25% cost per side.

## Checks

```powershell
.venv\Scripts\python.exe -m pytest
.venv\Scripts\ruff.exe check src tests scripts
.venv\Scripts\mypy.exe --strict src/market_predictor scripts
```

CI runs the same three. More: [code map](docs/code_design.md), [engineering rules](AGENTS.md).
