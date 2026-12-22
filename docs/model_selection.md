# FR-007 | Model selection before holdout evaluation

This protocol records decisions after [development benchmarking](model_benchmarking.md) and before reviewing September–October outcomes. The code and benchmark definitions come from commit `66c29db`. The [selection configuration](../configs/model_selection.yaml) lists the exact candidate IDs.

## Decision rule

Select one primary per input scenario using the lowest unrounded pooled mean absolute error (MAE) in USD per shipment across the 29,222 March–August evaluation shipments. Every load receives equal weight. If scores tie exactly, prefer lower worst-fold MAE, then ascending model ID. This rule is an analysis choice for this project. The benchmark results guided its adoption, so those results are development estimates.

| Scenario | Primary | Pooled MAE | Comparisons |
|---|---|---:|---|
| Validation loads with a market field | F10 Elastic Net on price | $104.49 | F10 price OLS and F08 price Ridge |
| Fixed December shipment without a market field | F05 OLS on rate per mile | $139.21 | F05 price OLS and F05 rate-per-mile XGBoost |

The Elastic Net advantage over price OLS is roughly three cents per shipment. Ridge has the best worst-fold MAE. These small differences give limited evidence of a durable advantage. The validation pipeline uses the existing training-fitted imputation for individual missing market values.

F05 rate-per-mile OLS had the lowest pooled and worst-fold errors among the no-market candidates. XGBoost had lower MAE on the 226 comparable shipments across multiple routes. This small subgroup is a diagnostic. It does not determine the primary. Multiply rate-per-mile predictions by each shipment's distance before scoring.

## Evaluation procedure

1. Reproduce the six configurations and their development metrics before accessing holdout labels. Record the Git revision of the protocol and model definitions before evaluation.
2. Fit each candidate once on 38,477 January–August shipments. Fit every learned transformation on that partition. Exclude the target, load ID, quote signal and outcome-derived anomaly labels from model inputs.
3. Predict the same 9,523 September–October loads for every candidate. Exclude the market field from F05. Use the existing chronological split plan. Verify one finite prediction per ID, exact coverage and disjoint training and evaluation sets. Report any nonpositive predictions and investigate them before generating submission files. Preserve raw scores.
4. Report the designated primaries first and label the other four as comparisons. Include all shipments, including extreme errors. Report pooled MAE, RMSE, median and 95th-percentile absolute error, WAPE, percentage within 10% and mean bias (prediction minus posted rate). Show monthly MAE and bias, equipment and distance breakdowns, and counts for missing market values and comparable Dry Van loads (324–396 miles and 28,800–35,200 lb).
5. Document changes versus development performance and any limitations. The holdout measures forward performance under the observed shipment mix. It cannot establish accuracy for the eight unseen validation cities or the fixed December route.

## How to handle a surprise

A comparison model winning on the holdout does not automatically replace a primary. Publish the difference. Any later selection, recalibration or tuning based on these outcomes makes this period part of development for the revised approach. Record the revision and seek new future data for an independent estimate. If an implementation error invalidates a run, describe the defect and preserve the original result separately.

For December, reconstruct coordinates only from available training history. Apply the existing weekday features without inventing daily market values, holiday effects or price adjustments. With the other inputs fixed, the F05 model can produce at most seven distinct weekday estimates. Interpret these as calendar-based scenario estimates.

## Check the protocol

After running the FR-006 benchmarks, run `uv run --locked python scripts/check_selection.py`. This checks the shortlist and its ranking. It reads only the YAML and the aggregate shortlist CSV. The registry and holdout evaluation are separate steps.
