# SPY ten-session direction test

This offline experiment predicts whether SPY's as-traded opening price will be higher ten XNYS sessions after entry. It evaluates a market forecast separately from individual stock selection. The decision uses the preceding SPY close and index closes lagged by two sessions. Cboe SKEW is the options feature: it summarizes SPX option-implied tail risk across the market.

All four specifications use the same L2 logistic regression, fixed settings, training-only standardization, eligible sessions and 0.50 probability threshold. Price features are trailing 1-, 5- and 20-session returns and 20-session realized volatility. The VIX arm adds the VIX level and VIX/VIX3M. The options arm adds the SKEW level and its five-session change. The fourth arm includes both groups.

Training requires an observed ten-session exit strictly before January 3, 2022. The model stays frozen through May 28, 2024. The classification report evaluates every common, mature daily forecast. Adjacent forecasts overlap, so the report includes paired 20-session block-bootstrap intervals for accuracy differences. Historical archives were retrieved retrospectively; dates are out of sample for this fit and have been used by other project research.

The funded strategy starts with one allocation at the January 3 open. Every tenth session it holds SPY for an up forecast or cash for a down or unavailable forecast. Unchanged positions roll. SPY total returns include dividends, cash earns zero, and each actual purchase or sale costs 10 basis points, including final liquidation. The report also gives 20-basis-point costs and all ten possible starting offsets. The primary result uses the first offset. Daily opening NAV supports drawdown measurement.

Run from the Market Predictor checkout with a new output directory:

```powershell
.\.venv\Scripts\python.exe -m market_predictor.research_cli compare-spy-direction --root . --output-dir data/reports/spy_direction_run
```

`report.json` contains the dates, sample counts, feature definitions, input hashes, metrics and sensitivities. `predictions.csv` records each probability, its realized price return and the matched total return. The final ten rows have pending labels. `portfolio_nav.csv` contains funded daily opening values for the four policies and buy-and-hold.

## December 6 replay

The fit used 597 dates with known outcomes before 2022. On the 593 mature forecast dates, 342 ten-session price changes were positive. Price alone and price with VIX predicted up on all 593. Adding SKEW produced 338 correct forecasts with either feature combination. At the primary rebalance offset, buy-and-hold earned 15.57% net, price plus SKEW earned 13.28%, and the other three policies matched buy-and-hold. All four policies experienced a 26.29% maximum drawdown measured at daily opens. This evaluation did not establish incremental direction-prediction skill from VIX or SKEW. [Replay metrics](../../data/reports/spy_direction_20261206_verified/report.json)
