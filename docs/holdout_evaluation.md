# Freight pricing on later shipments

**The model with the market index lost its development advantage in September and October.** Elastic Net underestimated posted rates by $109.58 on average. The rate-per-mile regression underestimated them by $21.42. The largest gaps appeared on long hauls.

The [selection protocol](model_selection.md) fixed six candidates and two primary assignments at commit `7546531` before evaluation. The [development benchmark](model_benchmarking.md) covered 29,222 shipments in three expanding-window evaluations from March through August 2025. For this test, each model trained on 38,477 January–August shipments and predicted the same 9,523 September–October shipments. All six models generated predictions before holdout scoring. Every shipment contributes to the overall metrics.

## Results by input availability

All dollar values are per shipment. MAE is mean absolute error. Bias is predicted minus posted price, so negative values indicate underpricing. RPM models predict dollars per mile and convert back to shipment prices for scoring.

| Inputs | Model | CV MAE | Holdout MAE | Bias | Within 10% |
|---|---|---:|---:|---:|---:|
| Market available | **F10 Elastic Net · primary** | $104.49 | $139.25 | −$109.58 | 96.84% |
| Market available | F10 price OLS | $104.52 | $139.31 | −$109.57 | 96.91% |
| Market available | F08 Ridge | $104.97 | $144.97 | −$116.94 | 96.67% |
| Market omitted | **F05 RPM OLS · primary** | $139.21 | $106.81 | −$21.42 | 98.37% |
| Market omitted | F05 price OLS | $140.13 | $106.65 | −$21.67 | 97.68% |
| Market omitted | F05 RPM XGBoost | $147.74 | $110.47 | −$20.27 | 97.79% |

![Development and holdout MAE for six frozen candidates](figures/29_holdout_performance.png)

Price OLS had the lowest holdout MAE, $0.16 below RPM OLS. The holdout is for reporting only. The original validation and December assignments remain in place. Selecting a new winner on these results would require a fresh evaluation period to estimate performance independently.

## Where the gap appeared

RPM OLS had lower MAE in all eight complete weeks, the final five days, all three equipment types and all six mileage bands. Its advantage averaged $32.44 per shipment and exceeded $66 in both bands starting at 1,500 miles.

![Difference between primary model MAEs by week and distance](figures/30_holdout_segments.png)

The 144 shipments outside half to twice their historical equipment and distance group's median RPM contributed just $0.09 to the overall $32.44 gap. Both models made large errors on those loads. The other 9,379 shipments contributed $32.35. The 73 shipments with missing market values contributed about −$0.02 to the gap in a separate breakdown.

## Did the market feature still help?

The primary models differ in several ways. To isolate the market interaction, an exploratory comparison after scoring held the price target, OLS estimator, scaling and other features fixed. F03 omits the interaction and F10 includes it. Positive gains indicate lower error with the interaction.

| Period | F03 MAE | F10 MAE | Gain |
|---|---:|---:|---:|
| March–August CV | $140.79 | $104.52 | +$36.27 |
| September | $107.51 | $145.24 | −$37.73 |
| October | $108.60 | $133.61 | −$25.01 |
| September–October pooled | $108.07 | $139.31 | −$31.25 |

![Market index and posted RPM over time with the holdout shaded](figures/31_holdout_market.png)

The median index fell from 1.1200 to 0.9281 while median posted RPM rose from $2.1412 to $2.1616. Of 9,450 observed holdout index values, 7,060 fell at or below the training first quartile. Correlation between daily median levels fell from 0.82 to 0.35, while correlation between daily changes moved from 0.40 to 0.36. These results flag a risk in relying on the index level. They do not establish why the relationship changed or how it will behave in November and December.

## Evidence for the December shipment

The fixed request covers Lexington to Fort Wayne by Dry Van, 360 miles and 32,000 lb. Comparable loads fall within 10% of both distance and weight, inclusive. These overlapping groups describe September and October performance of the December primary model.

| Group | Loads | MAE | Median absolute error | Within 10% |
|---|---:|---:|---:|---:|
| Comparable across 59 routes | 76 | $98.70 | $18.57 | 97.37% |
| September comparable | 34 | $196.92 | $19.46 | 94.12% |
| October comparable | 42 | $19.19 | $16.94 | 100% |
| Dry Van on the directed lane | 4 | $9.72 | $5.36 | 100% |
| Comparable on the directed lane | 0 | — | — | — |

![Signed errors and concentration of absolute error for 76 comparable shipments](figures/32_december_peers.png)

Two September underpredictions of $3,038.01 and $3,031.38 accounted for 80.91% of all absolute error across the 76 loads. Both remain in the scores. No holdout shipment on the exact lane passed both tolerances. The four lane observations cannot establish accuracy for the fixed load, and December outcomes remain unknown.

## Reproduce the analysis

With the original datasets and FR-006 benchmark outputs in place, run these commands from the repository root. The scripts write local results under `artifacts/metrics` and `artifacts/figures`. The figures above are snapshots for review.

```powershell
uv run --locked python scripts/check_selection.py
uv run --locked python scripts/evaluate_holdout.py
uv run --locked python scripts/diagnose_holdout.py
uv run --locked python scripts/diagnose_december.py
uv run --locked pytest tests/test_holdout.py -q
```
