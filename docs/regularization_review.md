# FR-010 | Regularization review and stopping decision

**Decision.** Close the regularization search for this submission. Keep the [registered assignments](../configs/model_selection.yaml) for validation and December. The next work examines generalization with fixed estimators. It does not select new parameters.

## Evidence from development folds

The [linear benchmark](model_benchmarking.md) used three expanding training windows to predict March–April, May–June and July–August 2025. Each configuration covers the same 29,222 shipments. Pooled mean absolute error (MAE) weights each shipment equally. The worst fold is the largest of the three fold MAEs.

Each feature set has one ordinary least squares (OLS) baseline, four Ridge penalties (0.1, 1, 10, 100) and six Elastic Net combinations (alpha 0.001, 0.01 or 0.1 crossed with L1 ratio 0.50 or 0.95). All 33 configurations predict total price directly. The table shows USD per shipment. Positive gains mean lower MAE than OLS on the same features.

| Features | Lowest pooled MAE setting | MAE | Gain over OLS | Folds beating OLS |
|---|---|---:|---:|---:|
| F10 | Elastic Net 0.001 / 0.95 | 104.49264 | 0.02735 | 3 of 3 |
| F08 | Elastic Net 0.001 / 0.95 | 104.95703 | 0.01000 | 1 of 3 |
| F05 | Ridge 1 | 140.08605 | 0.04013 | 2 of 3 |

The registered F10 Elastic Net reduced MAE relative to F10 OLS in all six months. Its advantage over F10 Ridge 1 was only $0.00359 per shipment. Elastic Net had smaller absolute error on 48.89% of loads. Its gains on some shipments outweighed losses on others. Ridge 1 had a slightly lower worst-fold MAE ($113.31952 versus $113.32124).

Removing one evaluation month at a time left the F10 Elastic Net advantage over Ridge 1 between $0.00007 and $0.00480. This check reaggregates existing predictions without refitting. The range describes sensitivity to month composition and has no confidence-interval interpretation.

## Scope and stopping rationale

- **Validation.** The selected Elastic Net lies at the smallest tested alpha and largest tested L1 ratio. The search cannot establish a global optimum. OLS provides an unpenalized reference, and the neighboring low-penalty alternatives are already very close. Increasing alpha to 0.01 at the same L1 ratio raised MAE by $0.55288. Further grid refinement has little support from these comparisons.
- **December.** The F05 price results do not evaluate regularization of the registered rate-per-mile model. The earlier benchmark measured $139.21348 for F05 RPM OLS versus $140.08605 for the best direct-price F05 setting. That difference also reflects the target transformation. Retain RPM OLS without claiming its penalty was optimized.
- **Other models.** The [temporal assessment](temporal_assessment.md) documents exploratory approaches after the September–October outcomes were known. Those months retain their report-only role in the original selection protocol. This review uses March–August scores only.

This is a retrospective stopping decision. No monetary threshold was specified before the search. Reopen model selection if fresh labeled periods become available, a scoring or implementation defect is identified, or the business objective changes. Specify the comparison and success criteria before evaluating new outcomes. Hidden November–December accuracy remains unknown.

## Reproduce

From the repository root, use the saved FR-006 linear benchmark artifacts. If absent, generate them with the first command.

```powershell
uv run --locked python scripts/benchmark_linear.py
uv run --locked python scripts/review_regularization.py
```

The review reconciles shipment IDs, dates, targets, fold assignments and MAEs against the saved predictions, folds and leaderboard. It writes `artifacts/metrics/fr010_regularization.csv` and `artifacts/metrics/fr010_en_pairs.csv`. It leaves fitted models and submission files unchanged.
