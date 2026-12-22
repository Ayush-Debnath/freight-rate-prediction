"""Numeric features for preprocessed freight shipments."""

import numpy as np
import pandas as pd


def build_shipment_features(
    frame: pd.DataFrame,
    *,
    nonlinear: bool = False,
) -> pd.DataFrame:
    """Build shipment features using Dry Van as the reference category.

    Weight deviations are measured in thousands of pounds relative
    to a fixed reference shipment weight of 32,000 lbs.
    """

    if not frame["equipment"].isin(["Dry Van", "Flatbed", "Reefer"]).all():
        raise ValueError("Missing or unsupported equipment type.")

    miles = frame["distance"].astype(float)
    weight = frame["weight"].astype(float)

    if not (miles.gt(0) & weight.gt(0)).all():
        raise ValueError("Expected positive distance and preprocessed weight.")

    out = miles.to_frame()

    # Equipment-specific intercepts and distance effects.
    for name in ("Flatbed", "Reefer"):
        out[name] = frame["equipment"].eq(name).astype(float)
        out[f"{name}_miles"] = out[name] * miles

    # Weight deviation and distance interaction.
    out["weight_delta"] = (weight - 32_000) / 1_000
    out["weight_miles"] = out["weight_delta"] * miles

    # Preserve information about original weight quality.
    for flag in ("missing_weight", "negative_weight"):
        out[flag] = frame[flag].astype(float)

    # Optional nonlinear distance transformations.
    if nonlinear:
        out["log_distance"] = np.log(miles)
        out["sqrt_distance"] = np.sqrt(miles)

    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite shipment features.")

    return out


def build_city_lookup(train: pd.DataFrame) -> pd.DataFrame:
    """Learn a single coordinate pair per city from training rows only."""

    parts = []

    for side in ("pickup", "delivery"):
        part = train[[side, f"{side}_lat", f"{side}_lon"]].copy()

        part.columns = ["city", "lat", "lon"]

        parts.append(part)

    cities = pd.concat(
        parts,
        ignore_index=True,
    ).drop_duplicates()

    if cities.empty or cities.isna().any().any():
        raise ValueError("Training cities require complete coordinates.")

    if cities["city"].duplicated().any():
        raise ValueError("Conflicting training coordinates for the same city.")

    lookup = cities.set_index("city").astype(float)

    if not (lookup["lat"].abs().le(90) & lookup["lon"].abs().le(180)).all():
        raise ValueError("Invalid training coordinates.")

    return lookup.sort_index()


def build_geographic_features(
    frame: pd.DataFrame,
    lookup: pd.DataFrame,
) -> pd.DataFrame:
    """Build geographic features from preprocessed shipment data.

    Preserve supplied coordinates and reconstruct missing coordinates
    using a training-only city lookup.
    """

    miles = frame["distance"].astype(float)

    if not (np.isfinite(miles) & miles.gt(0)).all():
        raise ValueError("Invalid distance.")

    out = pd.DataFrame(index=frame.index)

    for side in ("pickup", "delivery"):
        for axis, limit in (("lat", 90), ("lon", 180)):
            col = f"{side}_{axis}"

            supplied = frame[col].astype(float)

            fallback = frame[side].map(lookup[axis])

            values = supplied.fillna(fallback)

            if not values.abs().le(limit).all():
                raise ValueError(f"Missing or invalid coordinates in {col}.")

            out[col] = values

            out[f"{col}_miles"] = values * miles

    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite geographic features.")

    return out


def build_calendar_features(
    frame: pd.DataFrame,
    *,
    encoding: str = "weekday",
) -> pd.DataFrame:
    """Encode weekday effects per mile.

    Supported encodings are weekday indicators with Monday as
    the reference category and cyclical sine/cosine features.
    """

    dates = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    if dates.isna().any():
        raise ValueError("Missing shipment date.")

    miles = frame["distance"].astype(float)

    if not (np.isfinite(miles) & miles.gt(0)).all():
        raise ValueError("Invalid shipment distance.")

    day = dates.dt.dayofweek

    out = pd.DataFrame(index=frame.index)

    if encoding == "weekday":
        # Monday is the reference category.
        for number in range(1, 7):
            out[f"weekday_{number}_miles"] = day.eq(number).astype(float) * miles

    elif encoding == "cyclic":
        angle = 2 * np.pi * day / 7

        out["weekday_sin_miles"] = np.sin(angle) * miles
        out["weekday_cos_miles"] = np.cos(angle) * miles

    else:
        raise ValueError("Expected 'weekday' or 'cyclic'.")

    return out


def build_market_features(
    frame: pd.DataFrame,
    *,
    market_median: float,
    include_flag: bool = False,
) -> pd.DataFrame:
    """Construct market features using the fitted training median.

    Missing and invalid market observations must already have been
    imputed by the fitted freight preprocessor.
    """

    if not np.isfinite(market_median) or market_median <= 0:
        raise ValueError("Expected a positive, finite training median.")

    values = frame[["distance", "market_index"]].astype(float)

    if not np.isfinite(values.to_numpy()).all() or (values <= 0).any().any():
        raise ValueError("Expected positive, finite distance and cleaned market index.")

    flags = frame[["missing_market", "invalid_market"]]

    if not flags.isin([0, 1]).all().all():
        raise ValueError("Market flags must be binary.")

    unavailable = flags.eq(1).any(axis=1)

    delta = values["market_index"] - market_median

    if delta[unavailable].ne(0).any():
        raise ValueError("Market imputation does not match the training median.")

    out = pd.DataFrame(index=frame.index)

    out["market_miles"] = delta * values["distance"]

    if include_flag:
        out["market_unavailable"] = unavailable.astype(float)

    if not np.isfinite(out.to_numpy()).all():
        raise ValueError("Non-finite market features.")

    return out
