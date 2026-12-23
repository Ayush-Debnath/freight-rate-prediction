# How well do the frozen models generalize?

Both models scored almost equally well on fitted shipments and unseen shipments from the same historical dates. Across six comparisons, the largest absolute difference in mean absolute error (MAE) was **USD 0.19 per load**. Moving to later dates changed MAE by as much as **USD 58.06**. Forecasting across time remains the main concern.

The review retains the [frozen assignments](model_selection.md). It uses March–August 2025 development scores. September–October results remain in the [holdout evaluation](holdout_evaluation.md). November–December prices are unknown.

## Separating fit from time

For each cutoff, we divided the historical shipments into four groups within each calendar day using seed 42. Each fit used roughly three quarters of the history. Each historical shipment was scored once while excluded from fitting. All four fits also scored every shipment in the next two months. We averaged the four absolute errors per later shipment.

The same-period comparison measures interpolation. A fit may include other shipments from the same date and later historical dates than the excluded shipment. Only the subsequent two-month window measures forward performance. These 24 diagnostic fits use less training data than the full-history benchmarks.

![Same-period MAE gaps stay within 19 cents. Later-period gaps range from minus 25.09 to plus 58.06 dollars. The panels use different scales.](figures/35_temporal_gaps.png)

| Later window | Market KS | Elastic Net time gap | RPM OLS time gap | Elastic Net later bias | RPM OLS later bias |
|---|---:|---:|---:|---:|---:|
| Mar–Apr | 0.578 | +5.10 | +38.14 | −40.51 | −104.76 |
| May–Jun | 0.761 | +15.76 | +58.06 | −46.86 | −149.84 |
| Jul–Aug | 0.149 | −4.14 | −25.09 | −42.24 | −22.33 |

Time gap is later MAE minus unseen historical MAE, in USD per shipment. Bias is mean predicted price minus posted price. Both models underpredicted on average in all three later windows, even when MAE improved. Large misses can influence these means.

Market KS measures the largest difference between the historical and later cumulative distributions of observed market indices. May–June had the largest shift and the largest error increases. Three overlapping training histories cannot establish causality. RPM OLS does not use the market index.

We also reweighted historical out-of-sample errors to match later shipment shares by equipment and six mileage bands, with cut points at 250, 500, 1,000, 1,500 and 2,000 miles. The mix contribution was below USD 0.60 in absolute value in every comparison. For May–June RPM OLS, the mix contributed −0.59 and changes within groups contributed +58.66, giving +58.06 before rounding. The remaining change can include route, weight and price differences within those broad groups.

## Training size and model complexity

Each development evaluation window stayed fixed while nested samples retained approximately 25%, 50% and 75% of shipments from every training day. We averaged three seeds at each partial size and fitted the full sample once. Pooled MAE weights the three evaluation windows by shipment count, covering 29,222 unique loads.

| Model | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| F10 price Elastic Net | 109.18 | 107.47 | 105.45 | 104.49 |
| F05 RPM OLS | 145.35 | 140.19 | 139.38 | 139.21 |

The final quarter reduced pooled MAE by USD 0.96 and USD 0.17 respectively. Gains varied across folds. Adding shipments within known dates does not measure the value of adding newer dates.

In the matched FR-006 comparisons, all 14 tree alternatives had higher pooled MAE than the linear baseline for their feature set and target. On F10, the three absolute-loss boosting models beat Elastic Net in training and lost on later shipments in all three folds. The closest tree alternatives were HGB-L1 for F10 (USD 116.43) and XGB-L2 for F05 RPM (USD 147.74). These findings apply to the tested configurations. The [exploratory temporal study](temporal_assessment.md) evaluated other strategies separately.

## Why the largest errors matter

With full training histories, the largest 1% of absolute errors contributed USD 10.62 of Elastic Net’s USD 15.69 May–June MAE increase. For RPM OLS, the other shipments contributed USD 47.55 of the USD 58.36 increase. We ranked errors separately in each sample, rounded the tail count up and divided both contributions by the full sample size. All shipments remained in the scores.

Small same-period gaps offer little evidence of substantial memorization. They cannot rule out missing predictors, underfitting or dependence among nearby shipments. Monitor signed errors and MAE by month and distance as new labels arrive. Reassess any proposed model change on fresh chronological data.

## Reproduction

With the FR-006 linear, robust, tree and boosting benchmark outputs and shortlist available, run from the repository root.

```powershell
uv run --locked python scripts/review_regularization.py
uv run --locked python scripts/learning_curves.py
uv run --locked python scripts/review_gaps.py
uv run --locked python scripts/review_complexity.py
uv run --locked python scripts/review_temporal_shift.py
```

The scripts write tables under `artifacts/metrics/fr010_*.csv`. The figure is a static rendering of the fit_gap and time_gap columns in `fr010_temporal_shift.csv`. See the [regularization review](regularization_review.md) for the tuning decision.
