"""Verify freight pricing metrics and chronological evaluation."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.metrics import generalization_gaps, regression_metrics
from freight_rate.splits import build_split_plan

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def verify_known_metrics() -> None:
    """Verify metric calculations against manually computed results."""

    shipment_ids = [
        "A",
        "B",
        "C",
        "D",
    ]

    actual = pd.Series(
        [100.0, 200.0, 300.0, 400.0],
        index=shipment_ids,
    )

    predicted = pd.Series(
        [110.0, 180.0, 330.0, 320.0],
        index=shipment_ids,
    )

    metrics = regression_metrics(
        actual,
        predicted,
    )

    expected = {
        "n": 4,
        "mae": 35.0,
        "rmse": np.sqrt(1950.0),
        "r2": 0.844,
        "wape_pct": 14.0,
        "median_ae": 25.0,
        "p95_ae": 72.5,
        "mean_bias": -15.0,
        "within_10_pct": 75.0,
        "nonpositive_predictions": 0,
    }

    print("=" * 80)
    print("MATHEMATICAL METRIC VERIFICATION")
    print("=" * 80)

    for name, expected_value in expected.items():
        observed_value = metrics[name]

        assert observed_value is not None

        assert np.isclose(
            observed_value,
            expected_value,
            rtol=1e-10,
            atol=1e-10,
        ), f"Metric mismatch: {name}"

        print(
            f"[PASS] {name:<28} Expected: {expected_value:>12.6f} Observed: {observed_value:>12.6f}"
        )

    print("=" * 80)
    print("[SUCCESS] All mathematical metric checks passed.")


def verify_historical_benchmark() -> None:
    """Evaluate a distance-only baseline across development folds."""

    config = load_config(PROJECT_ROOT)

    datasets = load_datasets(config)

    development = datasets.development.copy()

    plan = build_split_plan(
        development[["load_id", "date"]],
        PROJECT_ROOT / "configs" / "validation.yaml",
    )

    train_records = []
    evaluation_records = []
    gap_records = []

    actual_parts = []
    prediction_parts = []

    for fold in plan.folds:
        train = development.iloc[fold.train_idx].set_index("load_id", verify_integrity=True)

        evaluation = development.iloc[fold.eval_idx].set_index("load_id", verify_integrity=True)

        model = LinearRegression()

        model.fit(
            train[["distance"]],
            train["posted_rate"],
        )

        train_predictions = pd.Series(
            model.predict(train[["distance"]]),
            index=train.index,
            name="predicted_rate",
        )

        evaluation_predictions = pd.Series(
            model.predict(evaluation[["distance"]]),
            index=evaluation.index,
            name="predicted_rate",
        )

        train_metrics = regression_metrics(
            train["posted_rate"],
            train_predictions,
        )

        evaluation_metrics = regression_metrics(
            evaluation["posted_rate"],
            evaluation_predictions,
        )

        gaps = generalization_gaps(
            train_metrics,
            evaluation_metrics,
        )

        train_records.append(
            {
                "fold": fold.name,
                **train_metrics,
            }
        )

        evaluation_records.append(
            {
                "fold": fold.name,
                **evaluation_metrics,
            }
        )

        gap_records.append(
            {
                "fold": fold.name,
                **gaps,
            }
        )

        actual_parts.append(evaluation["posted_rate"])

        prediction_parts.append(evaluation_predictions)

    train_summary = pd.DataFrame(train_records).set_index("fold")

    evaluation_summary = pd.DataFrame(evaluation_records).set_index("fold")

    gap_summary = pd.DataFrame(gap_records).set_index("fold")

    pooled_actual = pd.concat(
        actual_parts,
        verify_integrity=True,
    )

    pooled_predictions = pd.concat(
        prediction_parts,
        verify_integrity=True,
    )

    pooled_metrics = regression_metrics(
        pooled_actual,
        pooled_predictions,
    )

    assert len(pooled_actual) == 29_222

    assert pooled_actual.index.equals(pooled_predictions.index)

    assert np.isclose(
        evaluation_summary.loc["Fold 3", "mae"],
        189.0103,
        atol=0.01,
    )

    assert np.isclose(
        evaluation_summary.loc["Fold 3", "rmse"],
        644.6448,
        atol=0.01,
    )

    assert np.isclose(
        evaluation_summary.loc["Fold 3", "wape_pct"],
        7.9503,
        atol=0.001,
    )

    holdout_ids = set(development.iloc[plan.holdout.eval_idx]["load_id"])

    assert holdout_ids.isdisjoint(pooled_actual.index)

    print("\n" + "=" * 100)
    print("DISTANCE REGRESSION - TRAINING METRICS")
    print("=" * 100)

    print(train_summary.round(4).to_string())

    print("\n" + "=" * 100)
    print("DISTANCE REGRESSION - OUT-OF-TIME METRICS")
    print("=" * 100)

    print(evaluation_summary.round(4).to_string())

    print("\n" + "=" * 100)
    print("GENERALIZATION DIAGNOSTICS")
    print("=" * 100)

    print(gap_summary.round(4).to_string())

    print("\n" + "=" * 80)
    print("POOLED CROSS-VALIDATION PERFORMANCE")
    print("=" * 80)

    for name, value in pooled_metrics.items():
        if value is None:
            print(f"{name:<30}: Undefined")
        elif isinstance(value, int):
            print(f"{name:<30}: {value:,}")
        else:
            print(f"{name:<30}: {value:,.6f}")

    print("=" * 80)

    print("[PASS] Historical EDA benchmark reproduced.")
    print("[PASS] All three chronological folds evaluated.")
    print("[PASS] No duplicate evaluation identifiers.")
    print("[PASS] Correct actual-prediction alignment.")
    print("[PASS] All 29,222 evaluation predictions generated.")
    print("[PASS] Reserved holdout excluded from model evaluation.")

    print("=" * 80)
    print("[SUCCESS] Historical metric verification passed.")


def main() -> None:
    """Run mathematical and historical metric verification."""

    verify_known_metrics()
    verify_historical_benchmark()


if __name__ == "__main__":
    main()
