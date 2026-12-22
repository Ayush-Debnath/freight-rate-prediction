# Freight pricing model comparison

**Elastic Net averaged $104.49 in absolute error per shipment** across 29,222 shipments evaluated from March through August 2025. A distance-only regression averaged $200.25. The 47.8% reduction came almost entirely from feature engineering. With the same F10 inputs, ordinary least squares (OLS) came within three cents of Elastic Net.

These are development results used to shortlist candidates. September and October remain reserved for the final check.

## How the models were compared

Each split used all earlier months for training. Every candidate saw the same evaluation shipments. Imputation, scaling where applicable and model fitting were repeated within each training window. The ranking uses pooled mean absolute error (MAE) in USD, giving each shipment equal weight. Bias is the mean prediction minus the posted rate. Negative bias indicates underprediction.

| Training period | Evaluation period | Training loads | Evaluation loads |
|---|---|---:|---:|
| Jan–Feb | Mar–Apr | 9,255 | 9,855 |
| Jan–Apr | May–Jun | 19,110 | 9,696 |
| Jan–Jun | Jul–Aug | 28,806 | 9,671 |

The six experiment groups produced 99 entries. Matching 11 repeated references by shipment and prediction left 88 distinct configurations. The experiments covered simple pricing rules, feature additions, linear and robust regression, target transformations, random forests, histogram gradient boosting, XGBoost and LightGBM. The quote signal was excluded because its historical association with observed rates reversed across months.

## Candidates by available information

F10 combines distance, equipment, weight, nonlinear distance terms, geography and market information. F08 adds cyclic weekday features. F05 retains those weekday features and omits market information. The fixed December input lacks a market index. Its city coordinates can be reconstructed from historical records.

| Inputs | Candidate and training target | Pooled MAE | Worst fold MAE | Mean bias |
|---|---|---:|---:|---:|
| F10 | Elastic Net, price | $104.49 | $113.32 | −$43.18 |
| F10 | OLS, price | $104.52 | $113.37 | −$43.14 |
| F08 | Ridge, price | $104.97 | $111.99 | −$41.35 |
| F05 | OLS, rate per mile | $139.21 | $173.65 | −$92.43 |
| F05 | OLS, price | $140.13 | $174.41 | −$92.72 |
| F05 | XGBoost, rate per mile | $147.74 | $180.96 | −$91.34 |

![MAE by evaluation window for six shortlisted models](figures/28_model_shortlist.png)

**With market information**, Elastic Net had the lowest pooled MAE. Ridge had the lowest worst-fold MAE. The small pooled differences offer limited evidence for preferring one linear model over another.

**For the fixed December scenario**, the lowest pooled MAE without market information came from OLS trained on rate per mile. Across 226 Dry Van shipments within 10% of 360 miles and 32,000 lb, XGBoost averaged $38.37 in absolute error versus $42.03 for that OLS model. These shipments spanned multiple routes. The comparison is exploratory and does not establish accuracy on Lexington to Fort Wayne in December. The lack of a December market signal limits the interpretation of daily changes.

## Why large errors matter

Elastic Net put 97.65% of predictions within 10% of the posted price, yet its root mean squared error was $597.54. The largest 293 dollar errors accounted for 45.25% of absolute error and 97.50% of squared error. Among those loads, 183 underpredictions alone accounted for 91.10% of total squared error.

![Cumulative error concentration and posted prices versus Elastic Net predictions](figures/26_extreme_errors.png)

A second diagnostic flagged 395 shipments where the posted price was below half or above twice the prediction. Comparing observed rate per mile against historical medians for the same equipment and distance band flagged the same 395 shipments. The 102 additional cases outside the largest dollar errors were all below 1,000 miles.

Both checks use observed outcomes. They cannot identify these shipments before quoting or establish why the prices differed. All shipments remain in the reported metrics. The conclusions apply to the tested settings and periods.

## Reproduce the comparison

Run from the repository root with the assessment data in the configured locations. The scripts write local CSV files under `artifacts/metrics` and plots under `artifacts/figures`. The two images above are snapshots for GitHub readers.

```powershell
uv sync --locked
uv run --locked python scripts/check_integrity.py
uv run --locked python scripts/check_baselines.py
uv run --locked python scripts/benchmark_baselines.py
uv run --locked python scripts/ablate_features.py
uv run --locked python scripts/benchmark_linear.py
uv run --locked python scripts/benchmark_robust.py
uv run --locked python scripts/benchmark_trees.py
uv run --locked python scripts/benchmark_boosting.py
uv run --locked python scripts/audit_extreme_errors.py
uv run --locked python scripts/profile_extreme_errors.py
uv run --locked python scripts/shortlist_models.py
uv run --locked pytest -q tests/test_baselines.py tests/test_experiments.py
```

The ranking, shortlist and duplicate-reference audit are saved as `fr006_ranking.csv`, `fr006_shortlist.csv` and `fr006_references.csv`. Model-specific floating-point results can vary across environments.
