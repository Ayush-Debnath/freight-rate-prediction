# FR-011 | Can earlier errors improve later freight quotes?

## Decision and scope

Keep the [FR-008 exports](final_predictions.md) and the [frozen assignments](model_selection.md) unchanged. This review may nominate one validation challenger for a future test with fresh labels. December remains on F05 RPM OLS because the fixed shipment has no market inputs. The question is whether a correction learned from earlier forecasts reduces absolute error on later loads. A negative mean signed error alone does not justify increasing every price.

These rules were written after [FR-009](temporal_assessment.md) and [FR-010](generalization_review.md). All historical periods have been inspected. Results are exploratory. September–October retains its report-only role and is excluded from FR-011 fitting, comparison and nomination. November–December validation inputs and scorer output do not guide the search.

## Calendar and information available

| Score window in 2025 | Base fit through | Residual history | Loads | Role |
|---|---|---|---:|---|
| Mar–Apr | Feb 28 | None | 9,855 | Initialize calibration |
| May–Jun | Apr 30 | Mar–Apr | 9,696 | Compare |
| Jul–Aug | Jun 30 | May–Jun | 9,671 | Compare |

Train from January 1 through each cutoff. Assume prior labels are available by each cutoff. Fit preprocessing within each training window. Learn corrections exclusively from the immediately preceding block's original out-of-sample predictions for the same base model. Never use fitted residuals, revised forecasts or labels from the block being scored. Keep each correction fixed for two months.

Compare F10 price Elastic Net (EN) and FR-009 level_plus_departure (LPD) on identical IDs, dates and positive posted prices. LPD needs a complete same-day batch of market inputs and a trailing window ending on the prediction date. Report that dependency separately. Exclude future dates, quote_signal, identifiers as predictors, and target-derived features computed across the full dataset.

## Locked sequence

1. Check alignment and reproduce uncorrected fold MAEs. For each month and block report mean and median signed error (prediction minus price), share below zero, MAE, median absolute error and the largest 1% contribution to MAE. Retain every observation. Use these diagnostics for interpretation only.
2. Evaluate exactly two corrections on each base. Add the median of actual minus predicted USD from the previous block. Separately multiply price by the exponential of the median log ratio of actual to predicted price from that block. Do not combine corrections. The second method targets relative errors and must still earn its place on USD MAE.
3. Evaluate four fixed alternatives to EN, each independently. Add a pair of mileage hinges at 500 and 1,500 miles, remove market_miles, add market_miles interactions with Flatbed and Reefer, or replace squared loss with Huber regression (epsilon 1.35, alpha 0.0001) on the same standardized direct-price inputs. The hinge pair uses max(distance minus knot, 0). Keep the original EN settings for every EN variant. These are separate experiments.
4. Evaluate two fixed geometric blends of uncorrected EN and LPD. Give LPD weights 0.25 and 0.50 on log price. Both inherit the batch requirement. Do not optimize weights on evaluation labels.

This caps the search at ten challengers plus two references. The fixed settings replace a wider parameter sweep. Record all results, including losses. Reject nonfinite or nonpositive predictions without clipping or deleting loads. Stop on alignment or reference failures and correct implementation errors before scoring. Stop after the list even if no candidate qualifies. Any later expansion requires a separately documented rationale and new evaluation evidence.

## Scoring and stopping rule

Pool absolute USD errors across the 19,367 unique May–August shipments, weighting each shipment once. Report both two-month MAEs, monthly MAE, mean signed error, RMSE and share within 10%. Compare every candidate against both baselines on those same rows. Do not compare this pool directly with March–October MAE or use a sub-100 target to decide when to stop.

For a future evaluation shortlist, require all of the following.

- Reduce pooled MAE by at least USD 2 per shipment against the better pooled reference.
- Match or beat that same reference in each two-month block and improve in at least three of four months.
- Keep pooled RMSE within 1% above the reference or lower, with no increase in absolute pooled mean bias.
- Pass input-availability, forecast-order, row-coverage and finite positive output checks.

Use unrounded metrics. Rank qualifying candidates by pooled MAE, then worst block MAE, then candidate name. Break an exact reference tie in favor of EN. The thresholds are research choices to screen out small or concentrated gains. They carry no claim of statistical significance or guaranteed savings. Two comparison blocks provide limited evidence. If none qualify, retain the existing research references and stop.

## Reproduction and preservation

Run the following from the project root on the original workstation before and after the experiments.

```powershell
uv run --locked python scripts/check_calibration_protocol.py --verify-exports
```

Without the flag, the check requires only tracked files. The optional fingerprints identify the original workstation exports. A regenerated PNG may differ across rendering environments. Investigate differences before replacing any baseline. Keep research outputs under artifacts/metrics with the fr011_ prefix.
