"""Run read-only data quality diagnostics on freight datasets."""

from pathlib import Path

import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.quality import (
    coordinate_consistency,
    duplicate_profile,
    equipment_profile,
    geographic_profile,
    monthly_quality,
    numerical_profile,
    pricing_profile,
    quality_flags,
    unseen_location_profile,
)
from freight_rate.validation import validate_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]

EXPLORATION_CUTOFF = "2025-09-01"


def heading(title: str) -> None:
    """Print a formatted report heading."""
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def inspect_quality(name: str, dataframe: pd.DataFrame) -> None:
    """Display dataset-level quality diagnostics."""
    heading(f"{name.upper()} - NUMERICAL PROFILE")

    print(numerical_profile(dataframe).round(4).to_string())

    heading(f"{name.upper()} - QUALITY FLAGS")

    flags = quality_flags(dataframe)

    summary = pd.DataFrame(
        {
            "count": flags.sum(),
            "percentage": flags.mean().mul(100),
        }
    )

    print(summary.round(4).to_string())

    affected = flags.any(axis=1)

    print(f"\nTotal records     : {len(dataframe):,}")
    print(f"Affected records  : {affected.sum():,}")
    print(f"Affected percent  : {affected.mean() * 100:.4f}%")

    heading(f"{name.upper()} - EQUIPMENT ANALYSIS")

    print(equipment_profile(dataframe).round(2).to_string())

    heading(f"{name.upper()} - MONTHLY QUALITY PERCENTAGES")

    monthly = monthly_quality(dataframe)

    active_columns = monthly.columns[monthly.ne(0).any()]

    print(monthly[active_columns].round(4).to_string())

    heading(f"{name.upper()} - DUPLICATE ANALYSIS")

    for key, value in duplicate_profile(dataframe).items():
        print(f"{key:<35} {value:,}")

    heading(f"{name.upper()} - NEGATIVE WEIGHT SAMPLES")

    negative_weights = dataframe.loc[
        dataframe["weight"] < 0,
        [
            "load_id",
            "pickup",
            "delivery",
            "equipment",
            "distance",
            "weight",
            "date",
        ],
    ]

    print(negative_weights.head(10).to_string(index=False))

    print("\nNegative weight distribution:")
    print(negative_weights["weight"].describe().round(2).to_string())

    heading(f"{name.upper()} - GEOGRAPHIC CONSISTENCY")

    geography = geographic_profile(dataframe)

    print("Distance ratio distribution:")

    print(
        geography["distance_ratio"]
        .describe(percentiles=[0.01, 0.05, 0.95, 0.99])
        .round(4)
        .to_string()
    )

    below = geography["below_straight_line"]
    above = geography["above_twice_straight_line"]

    minimum_distance = geography["distance"].min()

    at_minimum = geography["distance"].eq(minimum_distance)

    print(f"\nBelow straight-line distance : {below.sum():,}")
    print(f"Above twice straight-line    : {above.sum():,}")
    print(f"Minimum reported distance    : {minimum_distance:.2f}")
    print(f"Records at minimum distance  : {at_minimum.sum():,}")
    print(f"Extreme ratio at minimum     : {(above & at_minimum).sum():,}")

    print("\nLargest distance ratios:")

    selected_columns = [
        "load_id",
        "pickup",
        "delivery",
        "distance",
        "haversine_miles",
        "distance_ratio",
    ]

    print(
        geography.nlargest(10, "distance_ratio")[selected_columns].round(4).to_string(index=False)
    )


def main() -> None:
    """Run the complete read-only data quality investigation."""
    config = load_config(PROJECT_ROOT)

    datasets = load_datasets(config)

    validate_datasets(datasets)

    development = datasets.development
    validation = datasets.validation

    heading("FREIGHT RATE PREDICTION - DATA QUALITY INVESTIGATION")

    print("[PASS] Dataset integrity verified.")
    print("[PASS] Dataset contracts validated.")

    inspect_quality("Development", development)
    inspect_quality("Validation", validation)

    heading("CROSS-DATASET COORDINATE CONSISTENCY")

    combined = pd.concat(
        [
            development.drop(columns="posted_rate"),
            validation,
        ],
        ignore_index=True,
    )

    coordinates = coordinate_consistency(combined)

    inconsistent = coordinates[coordinates > 1]

    print(f"Total unique cities             : {len(coordinates):,}")
    print(f"Cities with multiple coordinates: {len(inconsistent):,}")

    if not inconsistent.empty:
        print(inconsistent.to_string())

    heading("UNSEEN CITY AND ROUTE ANALYSIS")

    unseen = unseen_location_profile(development, validation)

    for key, value in unseen.items():
        if isinstance(value, float):
            print(f"{key:<30} {value:.4f}")
        else:
            print(f"{key:<30} {value}")

    heading("MARKET INDEX AND QUOTE SIGNAL COMPARISON")

    for column in ["market_index", "quote_signal"]:
        comparison = pd.DataFrame(
            {
                "development": development[column].describe(),
                "validation": validation[column].describe(),
            }
        )

        print(f"\n{column.upper()}")
        print(comparison.round(5).to_string())

    heading("PRICING DIAGNOSTICS - JANUARY TO AUGUST ONLY")

    pricing = pricing_profile(
        development,
        cutoff=EXPLORATION_CUTOFF,
    )

    print(f"Exploratory observations: {len(pricing):,}")

    print(
        pricing[["posted_rate", "rate_per_mile"]]
        .describe(percentiles=[0.01, 0.05, 0.95, 0.99])
        .round(4)
        .to_string()
    )

    nonpositive = pricing["posted_rate"].le(0).sum()

    print(f"\nNon-positive target values: {nonpositive:,}")

    print("\nHighest posted rates:")

    print(pricing.nlargest(10, "posted_rate").round(3).to_string(index=False))

    print("\nHighest rates per mile:")

    print(pricing.nlargest(10, "rate_per_mile").round(3).to_string(index=False))

    print("\nLowest rates per mile:")

    print(pricing.nsmallest(10, "rate_per_mile").round(3).to_string(index=False))

    heading("DATA QUALITY INVESTIGATION COMPLETED")

    print("No source files modified.")
    print("No observations removed.")
    print("No missing values imputed.")
    print("September-October pricing excluded from exploratory analysis.")


if __name__ == "__main__":
    main()
