# Market Predictor Engineering Covenant

Mandatory guardrails for humans and coding agents working in `C:\project\market-predictor`. Keep this file short, timeless, and focused on invariants that protect capital, point-in-time causality, and system stability.

---

## 1. Checkout & Repository Boundary

- **Single active checkout:** Use `C:\project\market-predictor` on `main` only. Do not create sibling clones, Git worktrees, or backup folders.
- **Clear repo boundary:** `market-predictor` (Python) owns data collection, point-in-time feature construction, model training, validation, shadow scoring, outcome maturation, monitoring, and model governance for long-only swing and investment horizons. Dedicated day-trading is retired.
- **Out of scope here:** Broker orders, live positions, capital sizing, portfolio risk execution, and user alerts belong exclusively to `trading_flow` (C#). Do not add them here, and never touch `trading_flow`, live paper orders, or Windows scheduled tasks unless explicitly asked.

---

## 2. Code Architecture & Design Standards

- **One canonical path:** Maintain one authoritative implementation per concern (`core/`, `evidence/`, `sources/`, `collection/`, `canonical/`, `universe/`, `catalysts/`, `features/`, `modeling/`, `cohorts/`, `evaluation/`, `research_api/`). Do not preserve dead code, obsolete aliases, or parallel shadow logic.
- **Self-describing names:** Name packages, modules, and classes strictly for what they do in plain domain words — no milestone labels (`w4_`, `d2_`, `step8_`), version suffixes (`v2`, `v3`), or vague grab-bags.
- **File size default (`<= 400` lines):** Split new or refactored Python modules into cohesive files of `<= 400` lines unless a single indivisible contract genuinely requires more (document exceptions in `docs/code_design.md`).
- **Stable `/v1/` API & layer boundaries:** Keep communicating HTTP APIs at `/v1/`. Keep `features/`, `modeling/bundles/`, `research_api/`, and `api.py` startup free of heavy ML fitters (`xgboost`, `sklearn`). `tests/test_import_boundaries.py` lists which package may import which.

---

## 3. Point-in-Time Causality & Honest Validation

- **Strict causal clocks:** Every price bar, membership span, SEC filing, news item, short-interest record, and macro print must carry an explicit availability timestamp/date and be used strictly when `available_at_utc <= cutoff_utc` (e.g., FINRA short interest aligns to **dissemination/publication date**, never settlement date; never backdate a feature to an earlier event date).
- **Explicit missingness:** Keep unavailable values explicitly `null`/`NaN` — never silently zero-fill or substitute neutral sentiment.
- **One judge, all start days:** Judge every strategy with `python -m market_predictor.evaluation` on all 21 possible start days. A fitted score may use only trades that had already closed when it was made. Never report a single start day. Costs are the broker fee per order plus half the bid-ask spread plus market impact. Compare with `SPY` and with owning every eligible stock, using daily-close maximum drawdown.
- **Stop on stale data:** A live run with any stale or missing input stops and saves nothing. News may only block or remove a stock, never add one.
- **Universe discipline:** Use point-in-time S&P 500 membership and dated operating-stock / exclusion authorities (`configs/runs/exclusions.toml` with machine-readable `reason_code`, applied strictly on dates `>= excluded_from_date` so historical backtests stay free of survivorship bias).

---

## 4. Honest Evidence, Governance & Communication

- **Chief Quant honesty:** Treat every claim as a hypothesis requiring reproducible evidence. Never manufacture confidence, profitability, or readiness. Mocks and synthetic fixtures belong in unit tests only — actual runs, backtests, and integration evidence must use real retained/provider data.
- **No fake passes:** Missing credentials, unreachable external gateways (e.g., IBKR Gateway, Azure), or unmatured live outcomes must stay explicitly `environment_pending` — never simulated into a pass.
- **Hard promotion gate:** All unpromoted models, shadow snapshots, and `/v1/research/*` routes must remain explicitly `research_only = true` and `actionable = false` until prospective shadow results pass and the owner explicitly approves promotion.
- **Plain-English reporting:** Explain what a strategy actually bought, how much it invested, where unused cash went, and when it sold. State exact units, denominators, comparison periods, `SPY` (the fund tracking the S&P 500), and maximum drawdown (largest drop from a prior daily closing peak) instead of vague jargon.

---

## 5. Secrets, Resources & Protected Data

- **Secrets hygiene:** Store secrets only in `.env` or secret stores — never in code, manifests, URLs, logs, reports, or Git (always redact auth query tokens like `FINVIZ_ELITE_AUTH`).
- **System RAM & leases:** Keep host system RAM strictly below `90%` (`core/runtime_memory.py`) and honor the shared `heavy-job.lock` lease (may be bypassed only when explicitly directed by the user for disjoint output paths that never touch concurrent jobs or live paper orders). Never leave background test servers or Python workers running.
- **Protected evidence:** Never delete raw provider data (`data/raw/`), canonical authorities (`data/canonical/`), or hash-bound accepted bundles as routine cleanup without an explicit retention decision.

---

## 6. Verification & Continuity

- **Targeted verification:** Run focused unit/causality/future-poison/boundary tests, `ruff check`, `mypy --strict` on changed modules, and `git diff --check` before committing.
- **Minimal living docs:** Keep `docs/code_design.md` (architecture map & monolith/duplication register) and `docs/reviews/active_edge_rebuild_handoff.md` (current branch state, verified hashes, blockers, next step) updated in place — do not create competing dated plans or handoffs.
