# FR-011 | Final model decision

**Keep both [FR-008 prediction files](final_predictions.md).** The validation model remains F10 price Elastic Net (EN). F05 rate-per-mile OLS remains the model for the fixed December shipment. None of the ten challengers met all five numerical criteria in the [protocol committed at c8ff3ec](calibration_protocol.md).

The 50/50 geometric blend achieved the lowest pooled historical MAE. It beat EN in three of four months. The protocol requires comparison with the stronger **pooled** reference, which was the market level and departure model (LPD). Against LPD, the blend won only June and July. Switching the reference after inspecting the results would change the decision rule.

## What the test measures

The models trained on expanding histories ending April 30 and June 30, 2025. Each forecast covers the next two months. March–April forecasts supplied the first calibration history. The comparison counts each of the 9,696 May–June and 9,671 July–August shipments once. All amounts are USD per shipment.

These periods had already been studied. This is an exploratory comparison on 19,367 loads. The [September–October evaluation](holdout_evaluation.md) remained outside FR-011 scoring. November–December validation accuracy remains unknown. The local scorer checks file compatibility.

## Where the blend helped

The two references had pooled mean absolute errors of 107.3197 for EN and 105.2428 for LPD. Taking the geometric mean of their uncorrected positive prices reduced MAE to 102.5586. Both blends require the complete same-day market batch used by LPD. The fixed December scenario lacks those market inputs.

| Frozen criterion | 50/50 blend versus LPD | Result |
|---|---|---|
| Pooled MAE reduction of at least 2 | 2.6842 | Pass |
| Match or improve both blocks | 1.2034 lower in May–June and 4.1688 lower in July–August | Pass |
| Strict improvement in at least three months | Two wins, two losses | Fail |
| RMSE at most 1% above reference | 627.42 versus 628.18 | Pass |
| No increase in absolute mean bias | 47.07 versus 49.27 | Pass |

![The 50/50 blend beat LPD in June and July. Omitting July leaves a pooled gain of USD 0.32.](figures/36_blend_stability.png)

All four leave-one-month-out gains were positive. Omitting July reduced the gain to 0.3161. Omitting June reduced it to 1.8048. This check reuses the same predictions and fixed reference. It measures sensitivity to the evaluation mix and supplies no new independent forecasts.

## Complete comparison

Positive gains mean lower MAE than LPD. The block count includes ties. Month wins require a strict improvement. The audit uses unrounded values.

| Challenger | MAE | Gain vs LPD | Blocks / 2 | Months / 4 |
|---|---:|---:|---:|---:|
| 50% LPD blend | 102.5586 | +2.6842 | 2 | 2 |
| 25% LPD blend | 103.9687 | +1.2741 | 1 | 2 |
| LPD multiplicative | 104.5324 | +0.7103 | 1 | 2 |
| LPD additive | 104.6382 | +0.6045 | 1 | 2 |
| EN multiplicative | 106.6436 | −1.4009 | 1 | 2 |
| EN additive | 106.9896 | −1.7469 | 0 | 2 |
| EN with mileage hinges | 107.2786 | −2.0358 | 0 | 2 |
| EN with equipment interactions | 107.6293 | −2.3866 | 0 | 2 |
| Direct-price Huber | 113.2142 | −7.9715 | 0 | 1 |
| EN without market term | 143.3976 | −38.1548 | 0 | 0 |

EN had a mean signed error of −44.55. A negative mean alone does not establish that raising every prediction will reduce absolute error. Earlier median corrections improved pooled MAE slightly against their respective bases, but their monthly gains varied. Removing the market term raised EN's MAE by 36.08 in this window. Its usefulness remains sensitive to the period, as the [prior temporal study](temporal_assessment.md) discusses.

The direct-price Huber replay differed from saved FR-006 prices by at most 0.36543410 per matched load. Its cause remains unresolved. By the triangle inequality, the MAE difference attributable to that discrepancy cannot exceed the same amount. That bound is smaller than the 7.97 deficit against LPD.

## Reproduction

Use the original data and locked environment. Generate the FR-009 replay and market component forecasts first using the [temporal assessment](temporal_assessment.md). The optional FR-006 robust prediction file enables the Huber comparison. Run from the repository root.

```powershell
uv run --locked python scripts/check_calibration_protocol.py
uv run --locked python scripts/review_calibration_bias.py
uv run --locked python scripts/evaluate_calibration.py
uv run --locked python scripts/evaluate_distance.py
uv run --locked python scripts/evaluate_market_removal.py
uv run --locked python scripts/evaluate_price_huber.py
uv run --locked python scripts/evaluate_market_interactions.py
uv run --locked python scripts/evaluate_blends.py
uv run --locked python scripts/audit_challengers.py
```

The audit checks the aligned predictions, calibration and blend formulas, and saved decisions. Figure 36 displays the EN_LPD50 row from the monthly and omission audit tables. On the original workstation, add `--verify-exports` to the protocol check to compare the two CSVs and scorer chart against their recorded hashes. End this search here. Any new model search requires new evaluation evidence and a separately documented rationale.
