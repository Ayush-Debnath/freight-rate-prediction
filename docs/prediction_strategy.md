# Final prediction strategy

Retain the two primary assignments recorded at `7546531` in the [selection protocol](model_selection.md). The [holdout evaluation](holdout_evaluation.md) identified a material risk of underpricing when using the market index. The following plan preserves the original selection rule and records that risk before refitting.

| Deliverable | Rows | Registered estimator | Output |
|---|---:|---|---|
| November–December validation | 12,000 | `F10/price/EN-0.001-0.95` | Total shipment price in USD |
| Lexington to Fort Wayne scenario | 31 | `F05/rpm/OLS` | Total USD after the registry converts RPM using 360 miles |

## Why retain the market input?

Elastic Net had the lowest pooled development MAE among the market candidates. The difference from price OLS was only $0.03 per shipment. The larger decision is whether to include market information at all. With the same OLS estimator and other features held fixed, adding the market interaction lowered development MAE by $36.27 and raised September–October MAE by $31.25. Elastic Net itself underpredicted by $109.58 on average in that period.

![Market index distributions for historical and submission periods](figures/33_validation_market.png)

The November–December median index was 0.9229, close to 0.9281 in September–October. The largest gap between the empirical cumulative distributions (KS distance) was 0.0527 against September–October and 0.4832 against January–October. These comparisons exclude missing values. The similarity raises concern that underpricing could recur. It says nothing directly about the unknown posted rates at a given index level.

Switching to RPM OLS based on September–October outcomes would use that period for model selection. The revised strategy would need fresh labeled data for an independent estimate. We retain the original assignments, apply no holdout-derived adjustment and make no claim that Elastic Net will outperform RPM OLS on the final loads.

## Refitting and output checks

- Refit each registered estimator and its preprocessing on all 48,000 labeled January–October shipments. Performance figures describe earlier fits. The refitted models have no independent score yet.
- Exclude shipment identifiers, quote signals and outcome-derived flags from features. Use training-derived handling for 249 missing market values and 310 missing or nonpositive weights in validation.
- Use supplied coordinates for validation. Eight cities absent from development affect 1,447 shipments. All have coordinates within geographic bounds. This check cannot establish location accuracy. Separately, 1,461 shipments use unseen directed lanes. These counts can overlap.
- For December, reconstruct coordinates from training history. Omit the market input at prediction time. The fixed shipment varies by weekday only, allowing at most seven distinct estimates. No holiday premium or manual price adjustment is applied.
- Preserve original inputs and template order. Require one finite positive total rate per row. Investigate invalid predictions before export. Never multiply the registry's dollar output by distance a second time.

## Reproduce the review

Run from the repository root after generating the FR-006 shortlist.

```powershell
uv run --locked python scripts/audit_validation_drift.py
uv run --locked python scripts/check_prediction_strategy.py
```

The check reads aggregate drift tables and the existing selection configuration. It does not train estimators or write predictions.
