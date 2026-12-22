"""Verify chronological validation splits against development data."""

from pathlib import Path

import numpy as np
import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.splits import build_split_plan

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Validate split boundaries, coverage and partition isolation."""

    config = load_config(PROJECT_ROOT)

    datasets = load_datasets(config)

    development = datasets.development[["load_id", "date"]].copy()

    development["date"] = pd.to_datetime(
        development["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    validation_config = PROJECT_ROOT / "configs" / "validation.yaml"

    plan = build_split_plan(
        development,
        validation_config,
    )

    expected_sizes = {
        "Fold 1": (9255, 9855),
        "Fold 2": (19110, 9696),
        "Fold 3": (28806, 9671),
        "Final holdout": (38477, 9523),
    }

    records = []

    evaluated_ids = set()

    print("=" * 100)
    print("FREIGHT RATE PREDICTION - TEMPORAL SPLIT VERIFICATION")
    print("=" * 100)

    for split in (*plan.folds, plan.holdout):
        train = development.iloc[split.train_idx]

        evaluation = development.iloc[split.eval_idx]

        train_ids = set(train["load_id"])
        evaluation_ids = set(evaluation["load_id"])

        assert len(train) > 0
        assert len(evaluation) > 0

        assert train_ids.isdisjoint(evaluation_ids)

        assert evaluated_ids.isdisjoint(evaluation_ids)

        assert train["date"].max() < evaluation["date"].min()

        assert train["date"].max() + pd.Timedelta(days=1) == evaluation["date"].min()

        assert (
            np.intersect1d(
                split.train_idx,
                split.eval_idx,
            ).size
            == 0
        )

        assert (
            len(train),
            len(evaluation),
        ) == expected_sizes[split.name]

        expected_dates = pd.date_range(
            start=evaluation["date"].min(),
            end=evaluation["date"].max(),
            freq="D",
        )

        observed_dates = pd.DatetimeIndex(evaluation["date"].unique()).sort_values()

        assert observed_dates.equals(expected_dates)

        evaluated_ids.update(evaluation_ids)

        records.append(
            {
                "Split": split.name,
                "Train start": train["date"].min().date(),
                "Train end": train["date"].max().date(),
                "Eval start": evaluation["date"].min().date(),
                "Eval end": evaluation["date"].max().date(),
                "Train rows": len(train),
                "Eval rows": len(evaluation),
            }
        )

    summary = pd.DataFrame(records)

    print()
    print(summary.to_string(index=False))
    print()

    holdout_ids = set(development.iloc[plan.holdout.eval_idx]["load_id"])

    for fold in plan.folds:
        training_ids = set(development.iloc[fold.train_idx]["load_id"])

        validation_ids = set(development.iloc[fold.eval_idx]["load_id"])

        assert training_ids.isdisjoint(holdout_ids)
        assert validation_ids.isdisjoint(holdout_ids)

    for previous, current in zip(
        plan.folds[:-1],
        plan.folds[1:],
        strict=True,
    ):
        previous_training = set(previous.train_idx)
        previous_evaluation = set(previous.eval_idx)

        current_training = set(current.train_idx)

        assert previous_training.issubset(current_training)

        assert previous_evaluation.issubset(current_training)

    cv_evaluation_count = sum(len(fold.eval_idx) for fold in plan.folds)

    assert len(plan.folds) == 3
    assert cv_evaluation_count == 29_222
    assert len(holdout_ids) == 9_523

    assert len(plan.holdout.train_idx) == 38_477

    assert len(plan.holdout.train_idx) + len(plan.holdout.eval_idx) == len(development)

    print("=" * 100)
    print("PARTITION SUMMARY")
    print("=" * 100)

    print(f"Development observations    : {len(development):,}")
    print(f"Cross-validation folds      : {len(plan.folds)}")
    print(f"Cross-validation predictions: {cv_evaluation_count:,}")
    print(f"Final training observations : {len(plan.holdout.train_idx):,}")
    print(f"Reserved holdout records    : {len(holdout_ids):,}")

    print("=" * 100)

    print("[PASS] Expected partition sizes.")
    print("[PASS] Strict chronological separation.")
    print("[PASS] Non-overlapping evaluation windows.")
    print("[PASS] Expanding training windows.")
    print("[PASS] Complete daily evaluation coverage.")
    print("[PASS] Disjoint training and evaluation identifiers.")
    print("[PASS] Final holdout excluded from development folds.")
    print("[PASS] Target-independent split construction.")

    print("=" * 100)
    print("[SUCCESS] Temporal split verification completed.")


if __name__ == "__main__":
    main()
