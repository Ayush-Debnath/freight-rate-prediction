"""Read-only data quality diagnostics for freight assessment datasets."""

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "market_index",
    "quote_signal",
]

SHIPMENT_KEYS = [
    "pickup",
    "delivery",
    "date",
    "equipment",
    "distance",
    "weight",
]

EARTH_RADIUS_MILES = 3958.8


def numerical_profile(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize numerical distributions and invalid values."""
    numeric = dataframe[NUMERIC_FEATURES]

    return pd.DataFrame(
        {
            "minimum": numeric.min(),
            "p01": numeric.quantile(0.01),
            "median": numeric.median(),
            "mean": numeric.mean(),
            "p99": numeric.quantile(0.99),
            "maximum": numeric.max(),
            "missing": numeric.isna().sum(),
            "negative": numeric.lt(0).sum(),
            "zero": numeric.eq(0).sum(),
        }
    )


def quality_flags(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Identify individual records containing potential quality issues."""
    return pd.DataFrame(
        {
            "missing_weight": dataframe["weight"].isna(),
            "negative_weight": dataframe["weight"].lt(0),
            "zero_weight": dataframe["weight"].eq(0),
            "missing_market": dataframe["market_index"].isna(),
            "invalid_market": dataframe["market_index"].le(0),
            "invalid_distance": dataframe["distance"].le(0),
            "invalid_quote": dataframe["quote_signal"].le(0),
            "same_location": dataframe["pickup"].eq(dataframe["delivery"]),
        },
        index=dataframe.index,
    )


def equipment_profile(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Summarize weight quality and distribution by equipment."""
    grouped = dataframe.groupby("equipment")["weight"]

    return grouped.agg(
        records="size",
        missing=lambda values: values.isna().sum(),
        negative=lambda values: values.lt(0).sum(),
        zero=lambda values: values.eq(0).sum(),
        minimum="min",
        median="median",
        maximum="max",
    )


def monthly_quality(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Calculate monthly quality issue percentages."""
    flags = quality_flags(dataframe)

    months = dataframe["date"].str[:7]

    summary = flags.groupby(months).mean().mul(100)

    summary["any_issue_pct"] = flags.any(axis=1).groupby(months).mean().mul(100)

    return summary


def duplicate_profile(dataframe: pd.DataFrame) -> dict[str, int]:
    """Check repeated shipment information without relying on identifiers."""
    excluded = {"load_id", "posted_rate"}

    feature_columns = [column for column in dataframe.columns if column not in excluded]

    return {
        "duplicate_ids": int(dataframe["load_id"].duplicated().sum()),
        "duplicate_features": int(dataframe.duplicated(subset=feature_columns).sum()),
        "duplicate_shipment_keys": int(dataframe.duplicated(subset=SHIPMENT_KEYS).sum()),
    }


def haversine_distance(dataframe: pd.DataFrame) -> pd.Series:
    """Calculate approximate great-circle distances in miles."""
    coordinates = dataframe[
        [
            "pickup_lat",
            "pickup_lon",
            "delivery_lat",
            "delivery_lon",
        ]
    ]

    lat1, lon1, lat2, lon2 = np.radians(coordinates.to_numpy(dtype=float).T)

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = np.sin(delta_lat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(delta_lon / 2) ** 2

    distance = 2 * EARTH_RADIUS_MILES * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    return pd.Series(
        distance,
        index=dataframe.index,
        name="haversine_miles",
    )


def geographic_profile(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Compare reported shipment distance against coordinate-based distance."""
    result = dataframe[["load_id", "pickup", "delivery", "distance"]].copy()

    result["haversine_miles"] = haversine_distance(dataframe)

    result["distance_ratio"] = result["distance"].div(
        result["haversine_miles"].where(result["haversine_miles"] > 0)
    )

    result["below_straight_line"] = result["distance"] < result["haversine_miles"]

    result["above_twice_straight_line"] = result["distance"] > 2 * result["haversine_miles"]

    return result


def coordinate_consistency(dataframe: pd.DataFrame) -> pd.Series:
    """Count distinct coordinate pairs associated with each city."""
    locations = []

    for role in ("pickup", "delivery"):
        subset = dataframe[[role, f"{role}_lat", f"{role}_lon"]].copy()

        subset.columns = ["city", "latitude", "longitude"]
        locations.append(subset)

    combined = pd.concat(locations, ignore_index=True)

    return combined.drop_duplicates().groupby("city").size().sort_values(ascending=False)


def unseen_location_profile(
    development: pd.DataFrame,
    validation: pd.DataFrame,
) -> dict:
    """Identify unseen cities and directional freight routes."""
    known_cities = set(development["pickup"]) | set(development["delivery"])

    validation_cities = set(validation["pickup"]) | set(validation["delivery"])

    unseen_cities = validation_cities - known_cities

    unseen_city_mask = validation["pickup"].isin(unseen_cities) | validation["delivery"].isin(
        unseen_cities
    )

    known_routes = pd.MultiIndex.from_frame(development[["pickup", "delivery"]])

    validation_routes = pd.MultiIndex.from_frame(validation[["pickup", "delivery"]])

    unseen_route_mask = ~validation_routes.isin(known_routes)

    return {
        "development_cities": len(known_cities),
        "validation_cities": len(validation_cities),
        "unseen_cities": sorted(unseen_cities),
        "unseen_city_loads": int(unseen_city_mask.sum()),
        "unseen_city_pct": float(unseen_city_mask.mean() * 100),
        "unseen_route_loads": int(unseen_route_mask.sum()),
        "unseen_route_pct": float(unseen_route_mask.mean() * 100),
    }


def pricing_profile(
    development: pd.DataFrame,
    cutoff: str,
) -> pd.DataFrame:
    """Construct pricing diagnostics using observations before the cutoff."""
    dates = pd.to_datetime(
        development["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    sample = development.loc[
        dates < pd.Timestamp(cutoff),
        [
            "load_id",
            "pickup",
            "delivery",
            "distance",
            "equipment",
            "weight",
            "posted_rate",
        ],
    ].copy()

    sample["rate_per_mile"] = sample["posted_rate"].div(
        sample["distance"].where(sample["distance"] > 0)
    )

    return sample
