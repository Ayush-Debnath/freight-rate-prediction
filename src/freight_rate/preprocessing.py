"""Training-only imputation for freight shipment features."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

REQUIRED = (
    "pickup",
    "delivery",
    "equipment",
    "date",
    "distance",
    "weight",
)

COORDS = (
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
)


def _prepare(X: pd.DataFrame) -> pd.DataFrame:
    """Validate and select permitted shipment input columns."""

    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a pandas DataFrame.")

    if X.empty or not X.columns.is_unique:
        raise ValueError("Expected rows and unique column names.")

    missing = set(REQUIRED).difference(X.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    out = X.reindex(
        columns=[
            *REQUIRED,
            *COORDS,
            "market_index",
        ]
    ).copy()

    for col in (
        "distance",
        "weight",
        "market_index",
    ):
        out[col] = pd.to_numeric(
            out[col],
            errors="raise",
        ).astype(float)

        if np.isinf(out[col]).any():
            raise ValueError(f"Infinite value in {col}.")

    if not out["distance"].gt(0).all():
        raise ValueError("Distance must be positive and finite.")

    return out


class FreightPreprocessor(TransformerMixin, BaseEstimator):
    """Clean shipment weight and market features.

    Imputation statistics are learned exclusively from
    the training observations supplied to fit.

    Geographic reconstruction and feature engineering
    are handled by subsequent pipeline components.
    """

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ):
        """Learn valid training-period imputation statistics."""

        frame = _prepare(X)

        weight = frame["weight"]
        market = frame["market_index"]

        if not weight.gt(0).any() or not market.gt(0).any():
            raise ValueError("Training requires positive weight and market observations.")

        valid = weight.where(weight.gt(0))

        medians = valid.groupby(
            frame["equipment"],
            observed=True,
        ).median()

        self.equipment_medians_ = medians.dropna().to_dict()

        self.weight_median_ = float(valid.median())

        self.market_median_ = float(market[market.gt(0)].median())

        return self

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Apply training-derived treatment without modifying inputs."""

        check_is_fitted(
            self,
            [
                "equipment_medians_",
                "weight_median_",
                "market_median_",
            ],
        )

        out = _prepare(X)

        weight = out["weight"]
        market = out["market_index"]

        out["missing_weight"] = weight.isna().astype("int8")

        out["negative_weight"] = weight.lt(0).astype("int8")

        out["zero_weight"] = weight.eq(0).astype("int8")

        out["missing_market"] = market.isna().astype("int8")

        out["invalid_market"] = market.le(0).astype("int8")

        fallback = out["equipment"].map(self.equipment_medians_).astype(float)

        fallback = fallback.fillna(self.weight_median_)

        out["weight"] = weight.where(
            weight.gt(0),
            fallback,
        )

        out["market_index"] = market.where(
            market.gt(0),
            self.market_median_,
        )

        return out
