# FR-009 | Temporal experiments and submission decision

## Decision

Keep the [FR-008 exports](final_predictions.md) and the assignments frozen at `7546531`. Use F10 price Elastic Net for the 12,000 November–December loads and F05 RPM OLS for the 31 Lexington–Fort Wayne estimates. End this round of tuning. Keep `level_plus_departure` as the leading fixed challenger for a future evaluation with fresh labels.

The [selection protocol](model_selection.md) reserved September–October for reporting. These experiments began after the [holdout results](holdout_evaluation.md) were known. The historical improvement is relevant, but choosing a replacement now would make that period part of model selection. No November–December labels were available to estimate accuracy. The supplied scorer validated the export format.

## Fixed models on 38,745 shipments

Each of four forecasts covers two months. Training expands from January through the month before each forecast. Each March–October shipment contributes once to pooled MAE. Bias is prediction minus posted price. All values below are USD per shipment.

| Method | MAE | Bias | RMSE | Worst two-month MAE |
|---|---:|---:|---:|---:|
| Weekly level and daily departure | 105.60 | −59.34 | 607.36 | 120.96 |
| Daily market Huber (B) | 105.95 | −67.51 | 608.17 | 121.23 |
| Geometric blend (V2) | 111.70 | −77.50 | 609.87 | 141.55 |
| Registered price Elastic Net | 113.04 | −59.50 | 609.20 | 139.25 |
| Registered RPM OLS | 131.25 | −74.98 | 614.46 | 173.65 |
| No-market Huber with residual correction (A) | 133.89 | −86.75 | 615.21 | 184.58 |

The challenger fits Huber regression to log USD per mile with a 30-day weight half-life. It separates the trailing seven-day average of daily market medians from the current day's deviation. It requires the same-day batch, including the scoring day's market observations. Its MAE improvement over Elastic Net was $7.43. The incremental improvement over B was only $0.35. Relative to B, it lost $13.70 in July and gained $14.84 in August. Daily market information remained unreliable late in the year.

The original Elastic Net had September–October MAE of $139.25 and bias of −$109.58. Its underpricing risk remains material. The [input drift review](prediction_strategy.md) found similar market index distributions in September–October and November–December. No observed validation prices establish whether the relationship persisted.

For the fixed December scenario, market values are unavailable. A beat RPM OLS in September–October, but lost by $2.64 across March–October. Only one comparable historical shipment matched the lane in the full training period. The all-route comparison cannot establish lane-specific accuracy.

## Decision rules and training windows

March–April supplied the initial history for the rules. Over the same 28,890 May–October shipments, choosing the preceding block's winner produced $104.81 MAE versus $110.97 for B. The rule chose B twice and V2 once. The entire gain came from the September switch. It would now select A, whereas using all preceding evaluation blocks would select B. Three decisions provide little evidence about future switching performance.

Truncating B's training history to 90 days raised primary MAE by $1.98. The June and August starts favored truncation by $4.92 across their shared evaluation pool. Those starts reuse shipments and are reported separately.

For 19,124 June–September shipments scored at both horizons, expanding-history MAE rose from $111.02 to $124.38 with the earlier training cutoff. Second-month error was higher in each of four matched months. This comparison holds shipments fixed while changing the information available at training. It cannot determine December error in advance.

## Reproduction

Run these commands from the repository root with the original datasets and locked environment. The final script reads saved predictions, checks alignment and writes aggregate tables. No command below replaces the submission files.

```powershell
uv run --locked python scripts/replay_v2.py
uv run --locked python scripts/compare_replay.py
uv run --locked python scripts/ablate_temporal.py
uv run --locked python scripts/check_temporal_choice.py
uv run --locked python scripts/check_market_components.py
uv run --locked python scripts/check_training_window.py
uv run --locked python scripts/assess_temporal.py
```

See `artifacts/metrics/fr009_assessment.csv` for both comparison populations and `artifacts/metrics/fr009_matched_horizons.csv` for paired forecast errors.
