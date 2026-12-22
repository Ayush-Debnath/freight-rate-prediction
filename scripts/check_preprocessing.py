"""Verify training-derived freight preprocessing across temporal folds."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.preprocessing import COORDS, FreightPreprocessor
from freight_rate.splits import build_split_plan

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FORBIDDEN_FEATURES = {
    "posted_rate",
    "predicted_rate",
    "quote_signal",
    "rate_per_mile",
    "load_id",
}

INDICATORS = [
    "missing_weight",
    "negative_weight",
    "zero_weight",
    "missing_market",
    "invalid_market",
]


def verify_transformation(
    original: pd.DataFrame,
    transformed: pd.DataFrame,
    preprocessor: FreightPreprocessor,
) -> None:
    """Verify treatment correctness and shipment alignment."""

    assert len(original) == len(transformed)

    assert original.index.equals(transformed.index)

    assert FORBIDDEN_FEATURES.isdisjoint(transformed.columns)

    assert transformed["weight"].gt(0).all()

    assert transformed["market_index"].gt(0).all()

    assert transformed["distance"].gt(0).all()

    assert np.isfinite(transformed[["weight", "distance", "market_index"]].to_numpy()).all()

    for indicator in INDICATORS:
        assert transformed[indicator].isin([0, 1]).all()

    weight = original["weight"]
    market = original["market_index"]

    valid_weight = weight.gt(0)
    valid_market = market.gt(0)

    np.testing.assert_array_equal(
        transformed.loc[valid_weight, "weight"],
        weight.loc[valid_weight],
    )

    np.testing.assert_array_equal(
        transformed.loc[valid_market, "market_index"],
        market.loc[valid_market],
    )

    np.testing.assert_array_equal(
        transformed["distance"],
        original["distance"],
    )

    expected_flags = {
        "missing_weight": weight.isna(),
        "negative_weight": weight.lt(0),
        "zero_weight": weight.eq(0),
        "missing_market": market.isna(),
        "invalid_market": market.le(0),
    }

    for column, expected in expected_flags.items():
        np.testing.assert_array_equal(
            transformed[column],
            expected.fillna(False).astype("int8"),
        )

    invalid_weight = ~valid_weight.fillna(False)

    expected_weights = (
        original["equipment"]
        .map(preprocessor.equipment_medians_)
        .astype(float)
        .fillna(preprocessor.weight_median_)
    )

    np.testing.assert_allclose(
        transformed.loc[invalid_weight, "weight"],
        expected_weights.loc[invalid_weight],
    )

    invalid_market = ~valid_market.fillna(False)

    assert (
        transformed.loc[
            invalid_market,
            "market_index",
        ]
        .eq(preprocessor.market_median_)
        .all()
    )


def main() -> None:
    """Evaluate preprocessing behaviour on all development folds."""

    config = load_config(PROJECT_ROOT)

    datasets = load_datasets(config)

    development = datasets.development.drop(columns=["posted_rate"]).copy()

    plan = build_split_plan(
        development,
        PROJECT_ROOT / "configs" / "validation.yaml",
    )

    records = []
    median_records = []

    print("=" * 90)
    print("FREIGHT RATE PREDICTION - PREPROCESSING VERIFICATION")
    print("=" * 90)

    for fold in plan.folds:
        train = development.iloc[fold.train_idx].set_index("load_id", verify_integrity=True)

        evaluation = development.iloc[fold.eval_idx].set_index("load_id", verify_integrity=True)

        original_train = train.copy(deep=True)

        original_evaluation = evaluation.copy(deep=True)

        preprocessor = clone(FreightPreprocessor())

        train_clean = preprocessor.fit_transform(train)

        fitted_state = deepcopy(vars(preprocessor))

        evaluation_clean = preprocessor.transform(evaluation)

        assert fitted_state == vars(preprocessor)

        assert train_clean.columns.equals(evaluation_clean.columns)

        pd.testing.assert_frame_equal(
            train,
            original_train,
        )

        pd.testing.assert_frame_equal(
            evaluation,
            original_evaluation,
        )

        verify_transformation(
            train,
            train_clean,
            preprocessor,
        )

        verify_transformation(
            evaluation,
            evaluation_clean,
            preprocessor,
        )

        valid_train_weights = train.loc[
            train["weight"].gt(0),
            "weight",
        ]

        valid_train_market = train.loc[
            train["market_index"].gt(0),
            "market_index",
        ]

        assert np.isclose(
            preprocessor.weight_median_,
            valid_train_weights.median(),
        )

        assert np.isclose(
            preprocessor.market_median_,
            valid_train_market.median(),
        )

        expected_equipment_medians = (
            train.loc[train["weight"].gt(0)]
            .groupby("equipment", observed=True)["weight"]
            .median()
            .to_dict()
        )

        assert preprocessor.equipment_medians_ == expected_equipment_medians

        median_records.append(
            {
                "Fold": fold.name,
                "Global weight": preprocessor.weight_median_,
                "Market": preprocessor.market_median_,
                **preprocessor.equipment_medians_,
            }
        )

        for name, transformed in [
            ("Train", train_clean),
            ("Evaluation", evaluation_clean),
        ]:
            records.append(
                {
                    "Fold": fold.name,
                    "Partition": name,
                    "Rows": len(transformed),
                    **{column: int(transformed[column].sum()) for column in INDICATORS},
                }
            )

        december = datasets.december_inputs.drop(columns=["predicted_rate"])

        december_clean = preprocessor.transform(december)

        assert len(december_clean) == 31

        assert december_clean.columns.equals(train_clean.columns)

        assert december_clean["missing_market"].eq(1).all()

        assert december_clean["market_index"].eq(preprocessor.market_median_).all()

        assert december_clean["weight"].eq(32_000).all()

        assert december_clean["distance"].eq(360).all()

        assert december_clean[list(COORDS)].isna().all().all()

        assert fitted_state == vars(preprocessor)

        print(f"\n[PASS] {fold.name}")
        print(f"Training records     : {len(train_clean):,}")
        print(f"Evaluation records   : {len(evaluation_clean):,}")
        print(f"Output columns       : {train_clean.shape[1]}")
        print("December compatibility verified.")

    print("\n" + "=" * 90)
    print("TRAINING-DERIVED IMPUTATION STATISTICS")
    print("=" * 90)

    print(pd.DataFrame(median_records).round(5).to_string(index=False))

    print("\n" + "=" * 90)
    print("DATA QUALITY INDICATORS")
    print("=" * 90)

    print(pd.DataFrame(records).to_string(index=False))

    print("\n" + "=" * 90)
    print("OUTPUT FEATURE COLUMNS")
    print("=" * 90)

    for column in train_clean.columns:
        print(f"  - {column}")

    print("\n" + "=" * 90)

    print("[PASS] All temporal folds processed.")
    print("[PASS] Training-only imputation statistics.")
    print("[PASS] Equipment-specific medians verified.")
    print("[PASS] Valid shipment values preserved.")
    print("[PASS] Invalid weight treatment verified.")
    print("[PASS] Market index treatment verified.")
    print("[PASS] Input DataFrames remain unchanged.")
    print("[PASS] Shipment index alignment preserved.")
    print("[PASS] Evaluation data cannot modify fitted statistics in tested cases.")
    print("[PASS] Forbidden predictor columns excluded.")
    print("[PASS] December input schema supported.")
    print("[PASS] Reserved holdout excluded from fitting.")

    print("=" * 90)
    print("[SUCCESS] Preprocessing verification completed.")


if __name__ == "__main__":
    main()
