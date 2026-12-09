# Machine Learning Research, Methodology & Empirical Results

> **Governance & Honesty Notice**
> Every model documented here is currently **`research_only = true`** and **`actionable = false`**.
> Comparisons use **SPY** (the exchange-traded fund tracking the S&P 500 index). **Daily-close maximum drawdown** is the largest percentage drop from a previous portfolio peak to a subsequent trough, measured at each trading day's market close. Out-of-sample research splits use provider split- and dividend-adjusted **research labels**. Historical backtests and held-out diagnostics do not authorize live trading on their own — prospective shadow tracking and formal promotion gates (`AGENTS.md §4.6`) are required first.

---

## 1. System Overview: Three Distinct Equity Cohorts

Market Predictor does not force one generic model onto every type of stock. Empirical testing across 7 years (`2019-07-09` through `2026-07-08`) proved that large-cap S&P 500 leaders, liquid mid-caps, and overnight earnings events respond to fundamentally different signals:

```mermaid
flowchart TB
    DATA["Point-in-Time Market & Catalyst Inputs<br/>(Alpaca SIP Bars, SEC EDGAR Filings & CompanyFacts, Direct-Issuer News, CBOE VIX/VIX3M)"]
    DATA --> C1["Cohort 1: sp500<br/>(Point-in-Time S&P 500)<br/>Continuous Two-Signal Momentum<br/>+ Negative News/SEC/Shock Exit"]
    DATA --> C2["Cohort 2: midcap_liquid<br/>(US Operating >= $2B Mcap, >= $15M ADV, 0% Biotech)<br/>Factor-Neutral Stage-2 SEC Ridge<br/>+ Hysteresis Buffer + VIX Shield"]
    DATA --> C3["Cohort 3: catalyst_earnings<br/>(Overnight 8-K Item 2.02 Releases)<br/>Day-1 Confirmation + SEC SUE<br/>(Observational Only)"]
    C1 --> BUNDLE["SHA-256 Sealed Bundle & Shadow Log<br/>(three_cohort_v1, actionable = false)"]
    C2 --> BUNDLE
    C3 --> BUNDLE
    BUNDLE --> API["Canonical V1 HTTP API<br/>(GET /v1/research/cohorts, POST /v1/research/cohorts/predict)"]
```

---

## 2. Empirical Results & Visual Charts

All four charts below are generated reproducibly from saved repository artifacts via:

```powershell
.venv\Scripts\python.exe scripts/generate_ml_results_charts.py
```

### 2.1 S&P 500 Continuous Two-Signal Momentum (`2019–2026`)

**What the strategy did:** On each trading session across `626` point-in-time S&P 500 constituents, **Signal 1 (Technical Momentum)** ranked stocks strictly on cross-sectional trend (`px_mom_12_1`, `px_mom_6_1`, 52-week high proximity, `above_sma50`, `above_sma200`). It bought up to `15` top-ranked leaders (`rank >= 85%`) at next-day market open (`open[t+1]`), kept unused capital invested in **SPY**, charged `10 bps` per side, and **continued holding winners** until rank dropped below `65%` (~71–92 trading sessions average hold). **Signal 2 (Catalyst & Shock)** ran independently to veto or exit stocks hit by negative direct-issuer news, dilutive/distress SEC filings, a single-day `-7%` excess drop on `>= 2x` 20-day volume, or macro panic (`VIX > VIX3M`).

![S&P 500 Continuous Two-Signal Net Return vs. SPY](assets/charts/sp500_two_signal_performance.svg)

| Strategy (`626` PIT S&P 500, `open[t+1]`, `10 bps`/side, idle in SPY) | Dev `2019–2024` Net Return | Dev vs. SPY (`+93.33%`) | Dev Max Drawdown | Held-Out `2024–2026` Net Return | Held-Out vs. SPY (`+45.63%`) | Held-Out Max Drawdown | Held-Out Excess at `2x` Fees |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SPY Buy & Hold (Benchmark)** | `+93.33%` | `0.00 pp` | `-33.79%` | `+45.63%` | `0.00 pp` | `-18.76%` | `0.00 pp` |
| **Signal 1 ONLY** (Momentum `hold >= 65%`, avg hold ~92d) | `+92.02%` | `-1.31 pp` | `-38.75%` | `+105.94%` | **`+60.31 pp`** | `-25.38%` | `+58.76 pp` |
| **Signal 2 ONLY** (News / SEC Catalysts Alone) | `+19.30%` | `-74.04 pp` | `-46.76%` | `+35.49%` | `-10.14 pp` | `-17.90%` | `-10.75 pp` |
| **Combined** (Sig 1 + Sig 2 Negative-News/Shock Exit) | `+83.32%` | `-10.01 pp` | `-38.08%` | **`+120.57%`** | **`+74.94 pp`** | `-24.06%` | **`+72.79 pp`** |
| **Combined + `VIX > VIX3M` Panic Shield** | `+87.64%` | `-5.69 pp` | `-34.71%` | **`+77.79%`** | **`+32.16 pp`** | **`-16.15%`** | **`+24.98 pp`** |

**Why Signal 1 & Signal 2 work best separated:**
1. **Why our old 39-indicator S&P 500 model failed (`NW t = 0.00`):** Mixing short-term mean-reversion (`RSI-14`, 5d/21d reversal) and low-volatility penalties into momentum pushed the strongest S&P 500 compounders — `NVDA` (avg rank `#174`), `LLY` (`#264`), `AVGO` (`#204`), and `AMD` (`#188`) — out of the Top 15.
2. **Why News/SEC works as a risk veto/exit rather than a standalone buyer:** Buying solely on headlines (`Signal 2 ONLY`) trailed SPY in both windows (`-74.04 pp` dev, `-10.14 pp` held-out). Using Signal 2 purely to **sell on negative news/filings/`-7%` high-volume shocks** triggered `38` defensive exits in `2024–2026`, adding **`+14.63 pp`** over Signal 1 alone (`+120.57%` vs. `+105.94%`).

### 2.2 Risk vs. Return Trade-Off (Held-Out Window)

![Risk vs Return Trade-Off in Held-Out Window](assets/charts/drawdown_vs_return_tradeoff.svg)

Adding the **`VIX > VIX3M` Panic Shield** moved the portfolio into the dominant upper-right quadrant during `2024–2026`: beating SPY by **`+32.16 pp`** (`+77.79%` vs. `+45.63%`) while suffering a **smaller worst drop** than SPY (`-16.15%` vs. `-18.76%`).

### 2.3 Mid-Cap Liquid Cohort & Portfolio Ablation (`2019–2024`)

Raw momentum failed on liquid mid-caps (`>= $2B` market cap, `>= $15M` 20-day median ADV, `>= $5` close, excluding ETFs/ADRs/MLPs and capping binary clinical biotech at `0%`) due to violent reversals and `25 bps`/side turnover friction. Instead, **factor-neutral residual learning (`stage2_bn_sec_ridge`)** paired with **hysteresis turnover buffering (`hold_rank_buffer = 50`)** and the **`VIX > VIX3M` panic shield** lifted the `Core 70% SPY + 30% Mid-Cap` portfolio by **`+12.18 pp`** — from `+81.45%` (`-10.79 pp`) to **`+93.63%` vs. SPY `+92.24%` (`+1.39 pp` net excess)** over `2019-07-09..2024-05-28`:

![Funded Portfolio Ablation Across Cohorts](assets/charts/midcap_ablation_progression.svg)

### 2.4 Out-of-Sample Cross-Validation Skill (`Purged Time-Block` vs. `Unseen-Issuer`)

![Cross-Validation Newey-West t-Statistic Diagnostics](assets/charts/cv_rank_lift_diagnostics.svg)

**Honest gate summary:** No cohort has yet cleared every strict pre-registered acceptance gate simultaneously (`NW t >= +2.0` on *both* Purged Time-Block CV and Unseen-Issuer CV plus positive concentration-stressed funded excess). The `$5B+` liquid mid-cap sensitivity slice did reach **`NW t = +2.68`** on `stage1_beta_neutral`, and S&P 500 continuous momentum showed strong out-of-sample held-out excess (`+74.94 pp` Combined, `+32.16 pp` with VIX shield), making prospective shadow tracking the next disciplined milestone.

### 2.5 Fundamentals Quality, Positive News Precursor Boost & Earnings Momentum (`2019–2026`)

Additional real-data ablations across `626` point-in-time S&P 500 stocks (`98.6%` causal SEC `company_facts` coverage) and `5,590` S&P 500 earnings episodes (`3,247` dev + `2,343` held-out) established three concrete design rules now implemented in `src/market_predictor/research_lane/fundamental_quality.py`:

| Research Test (`2019–2024` Dev vs. `2024–2026` Held-Out) | Dev (`2019–2024`) | Held-Out (`2024–2026`) | Design Rule Adopted |
|---|---|---|---|
| **S&P 500 Two-Signal + Real 16-Cat News Classifier + `VIX > VIX3M` Shield** | **`+94.84%`** (`+1.50 pp` vs. SPY) | **`+77.60%`** (`+31.97 pp`, MaxDD `-16.15%` vs. `-18.76%` SPY) | Beat SPY in **both** windows; enabled in `configs/runs/sp500_two_signal.toml`. |
| **Positive News / Upgrade / Contract Precursor Boost (`+0.10`, no VIX)** | **`+94.31%`** (`+0.97 pp` vs. SPY) | **`+102.77%`** (`+57.14 pp` vs. SPY, `+55.00 pp` at `2x` fees) | Use positive upgrades/contracts/guidance raises strictly as a bounded confirmation boost (`+0.05..+0.10`) on top of momentum, never a standalone buy. |
| **Forcing Valuation/Quality Fundamentals Into S&P 500 Momentum Rank** (`80/20` blend) | `+82.83%` (`-10.50 pp`) | `+43.63%` (`-2.00 pp`, down `-87.8 pp` vs. pure momentum) | On S&P 500, keep fundamentals as an **advisory scorecard** (`fundamental_growth_weight = 0.0` default) so high-multiple growth winners are not penalized. |
| **Overnight Binary Earnings Print (`T-1 -> T0`, Mom `>= 70%` + Growth `>= 50%`)** | `+0.13%` (`51.9%` win, `n=584`) | **`-0.46%`** (`44.1%` win, `n=370`) | **Blocked (`AVOID_OVERNIGHT_BINARY`)** — holding through unannounced prints lost money out of sample. |
| **Post-Earnings Drift (`T0 -> T+10`, Gap `>= +2%` + Mom `>= 65%` + Fund Growth `>= 50%` + Hygiene)** | **`+0.35%`/10d** (`50.8%` win, `n=193`) | **`+0.49%`/10d** (`52.6%` win, `n=135`) | **Active rule (`BUY_POST_EARNINGS_DRIFT`)** — fundamentals + momentum consistently confirm genuine post-earnings drift in both windows with zero calendar lookahead. |

---

## 3. Two-Signal Decision Architecture

Signal 1 (`TechnicalSignal`) and Signal 2 (`CatalystNewsSignal`) are computed independently in `src/market_predictor/research_lane/two_signal_engine.py` and combined through a strict, deterministic safety priority order:

```mermaid
flowchart TD
    IN["Daily / Intraday Stock State<br/>(Momentum Rank, SEC Filings, Direct News, -7% Vol Shock, VIX/VIX3M)"]
    IN --> P1{"1. VIX > VIX3M<br/>Macro Panic?"}
    P1 -- Yes --> A1["SELL_MACRO_PANIC<br/>(Park Active Exposure)"]
    P1 -- No --> P2{"2. Negative News /<br/>Dilution / Distress SEC /<br/>-7% on >=2x Vol Shock?"}
    P2 -- "Yes (Held)" --> A2["SELL_NEGATIVE_NEWS<br/>(Exit Open Position)"]
    P2 -- "Yes (Not Held)" --> A3["VETO_NEGATIVE_CATALYST<br/>(Block New Entry)"]
    P2 -- No --> P3{"3. Technical Score<br/>Available?"}
    P3 -- No --> A4["UNAVAILABLE<br/>(Abstain — Never Zero-Fill)"]
    P3 -- Yes --> P4{"4. Currently Held?"}
    P4 -- "Yes: Rank >= 65%" --> A5["HOLD<br/>(Let Winners Compound)"]
    P4 -- "Yes: Rank < 65%" --> A6["SELL_TECHNICAL<br/>(Trend Decayed)"]
    P4 -- "No: Rank >= 85%" --> A7["BUY<br/>(Top Momentum Leader)"]
    P4 -- "No: Rank < 85%" --> A8["HOLD / WATCH<br/>(No Entry)"]
```

---

## 4. Machine Learning & Quantitative Glossary (Plain English + Technical)

| Term | Plain-English Meaning | Technical / ML Definition |
|---|---|---|
| **Cross-Sectional Percentile Rank** | Where a stock finishes compared to all other stocks on the *same day* (`100%` = best, `0%` = worst). | Maps raw forward returns $r_{i,t}$ within each `(decision_date, cohort)` cross-section to tie-averaged centered ranks in `[-0.5, +0.5]`, removing broad market direction so the model learns relative stock selection. |
| **Spearman Rank IC (Information Coefficient)** | How closely the model's predicted order matches the actual future return order (`+1.0` perfect, `0.0` random). | Cross-sectional Spearman rank correlation $\rho_t = \mathrm{corr}(\mathrm{rank}(\hat{y}_{i,t}), \mathrm{rank}(y_{i,t}))$ averaged across evaluation dates. |
| **Newey-West HAC `t`-Statistic (`NW t`)** | A reliability score that checks whether the model's average edge is real or just lucky noise, even when multi-week returns overlap. | Heteroskedasticity- and autocorrelation-consistent `t`-statistic using Bartlett-kernel lag covariance so overlapping `10`- or `21`-session horizons do not inflate statistical significance. Our acceptance bar is `NW t >= +2.0`. |
| **Purged & Embargoed K-Fold CV** | Splitting historical dates into folds while deleting a safety buffer around every boundary so future prices can never leak into training. | Time-ordered K-fold cross-validation that purges any training row whose label window `[entry_date, exit_date]` overlaps the validation fold, plus an embargo gap after each test fold (`purged_cv.py`). |
| **Unseen-Issuer Group CV** | Testing the model on companies it has *never seen once* during training to prove it learned general rules, not memorized ticker names. | GroupKFold partitioned strictly by permanent `security_id` / SEC CIK so every issuer appears in either train or validation, never both. |
| **Point-in-Time (PIT) Universe & Survivorship Bias** | Using the exact list of companies that existed *on that historical date* — including companies that later went bankrupt or got bought out. | Prevents lookahead survivorship inflation by reconstructing historical S&P 500 membership and SEC CIK operating-company status causally (`<= decision_cutoff_utc`) with Form 15 / delisting checks. |
| **Factor Neutralization** | Removing sector bets, market beta, and volatility tilt from the target so the model has to find genuine company-specific winners. | Within-date OLS orthogonalization of centered rank targets against `[GICS sector dummies, beta_252d, idio_vol_60d]`, re-ranked to `[-0.5, +0.5]` with zero cross-date leakage (`cohort_estimators.py`). |
| **Two-Stage Residual Ridge Regression** | Starting from a clean factor-neutral price baseline (Stage 1) and letting a regularized linear model learn only the extra return explained by SEC filings (Stage 2). | Fits an L2-regularized `Ridge` estimator (`alpha = 200.0`) on residuals $y - \hat{y}_{\text{stage1}}$ using strictly causal SEC content features (`dilutive_offering`, `accounting_distress`, `activist_13d`, `sue_eps_surprise`, `8-K 2.02` reactions). |
| **Hysteresis Turnover Buffering** | Being strict about which new stocks you buy, but patient about selling stocks you already own — cutting pointless trading fees. | Asymmetric entry/exit thresholds: e.g., S&P 500 buys at `rank >= 85%` and holds until `rank < 65%`; Mid-Caps buy Top `20` and hold until rank falls past `#70` (`hold_rank_buffer = 50`). |
| **`VIX > VIX3M` Panic Shield (Backwardation)** | Normally, 3-month market fear (`VIX3M`) is higher than 1-month fear (`VIX`). When 1-month fear spikes *above* 3-month fear, the market is in acute panic, so the shield parks active stock picks. | Macro term-structure inversion regime filter (`vix_close > vix3m_close` from causal prior-close CBOE data) that shifts active stock sleeves to cash/benchmark until volatility normalizes. |
| **Daily-Close Maximum Drawdown** | The worst peak-to-valley loss an investor would have endured from a prior portfolio high. | $\min_t \left(\frac{V_t}{\max_{s \le t} V_s} - 1\right)$ computed on daily market-close mark-to-market equity curves. |
| **Execution Fillability Guard** | Pre-trade safety check ensuring every stock in a buy basket has enough real trading volume to fill cleanly without distorting weights. | Enforces `actionable == true`, fresh roster & SEC coverage, `0%` binary biotech, order size `<= 5%` opening bar & `<= 0.25%` 20d ADV, expected deployment `>= 90%`, and max weight skew `<= 2.0 pp` (`three_cohort_shadow.py`). |

---

## 5. Reproducing Results With Config Files

Every run is driven by a strictly validated TOML file under `configs/runs/`:

```powershell
# 1. Re-run three-cohort training, purged CV, and bundle export
.venv\Scripts\python.exe -m market_predictor.research_lane.train_three_cohorts --config configs/runs/three_cohort_train.toml

# 2. Record and verify an immutable shadow snapshot (actionable=false)
.venv\Scripts\python.exe -m market_predictor.research_lane.three_cohort_shadow --config configs/runs/shadow_daily.toml

# 3. Regenerate all 4 SVG charts in docs/assets/charts/
.venv\Scripts\python.exe scripts/generate_ml_results_charts.py
```
