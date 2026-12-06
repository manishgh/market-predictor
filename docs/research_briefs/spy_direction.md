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

## Historical tests of market-wide options signals

The follow-up selected regularization on 2022 data, excluded labels that crossed the training boundaries, refit before January 2023, and scored 342 ten-session outcomes through May 2024. SPY rose on 235 dates. Price alone predicted up on every date, giving 68.71% accuracy, 50.00% balanced accuracy and 0.595 AUC. Adding the VIX level and term structure gave 0.583 AUC, SKEW gave 0.540, and both groups gave 0.543. All four policies held SPY for all 35 primary rebalance periods and earned 39.57% net including dividends and 10 basis points per side. These dates were excluded from the fit and had appeared in previous research. [Chronological test](../../data/reports/options_acquisition_20261206/historical_spy_direction_extension.json)

The OCC total-volume series covers every session in the price study. The equity and index/other volume features gave 0.548 AUC, 51.02% balanced accuracy and the same primary portfolio return as price alone. Total volume counts contracts regardless of the party initiating a trade or its exposure. [OCC volume test](../../data/reports/options_acquisition_20261206/historical_spy_occ_volume.json)

The official Cboe equity and index put/call ratios were available on all 1,168 XNYS dates from October 7, 2019 through May 28, 2024. The study verified the underlying contract counts and published ratios, lagged both by two sessions, and refit the price comparison on the same shorter training history. Price AUC was 0.587 and price plus put/call AUC was 0.555. Both predicted up on all 342 test dates, earning the same as SPY at every tested rebalance offset. [Put/call direction test](../../data/reports/options_acquisition_20261206/historical_spy_cboe_put_call.json)

A separate regression used the absolute ten-session SPY open-to-open price change as its target. On the same 342 dates, mean absolute forecast errors were 1.13 percentage points for price, 1.22 for price plus VIX, 1.16 for price plus SKEW, and 1.25 for all three. This target measures the net price displacement over ten sessions. A realized-variance forecast would also account for the intervening daily moves. [Move-size test](../../data/reports/options_acquisition_20261206/historical_spy_move_size.json)
