"""Fold-specific feature construction for freight pricing."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from freight_rate.features import (
    build_calendar_features,
    build_city_lookup,
    build_geographic_features,
    build_market_features,
    build_shipment_features,
)
from freight_rate.preprocessing import FreightPreprocessor


class FreightFeatureTransformer(TransformerMixin, BaseEstimator):
    """Construct configurable freight pricing features.

    Preprocessing statistics and geographic mappings are learned
    exclusively from observations supplied during fitting.

    Parameters
    ----------
    nonlinear : bool, default=False
        Include logarithmic and square-root distance features.

    geography : bool, default=False
        Include location coordinates and distance interactions.

    calendar : str, default="none"
        Calendar encoding. Supported values are "none",
        "weekday" and "cyclic".

    market : str, default="none"
        Market feature configuration. Supported values are
        "none", "interaction" and "flagged".
    """

    def __init__(
        self,
        *,
        nonlinear: bool = False,
        geography: bool = False,
        calendar: str = "none",
        market: str = "none",
    ):
        self.nonlinear = nonlinear
        self.geography = geography
        self.calendar = calendar
        self.market = market

    def fit(
        self,
        X: pd.DataFrame,
        y=None,
    ):
        """Learn preprocessing statistics and output feature schema."""

        if not isinstance(self.nonlinear, bool) or not isinstance(self.geography, bool):
            raise TypeError("nonlinear and geography must be booleans.")

        if self.calendar not in ("none", "weekday", "cyclic"):
            raise ValueError("Invalid calendar configuration.")

        if self.market not in ("none", "interaction", "flagged"):
            raise ValueError("Invalid market configuration.")

        processor = FreightPreprocessor()

        clean = processor.fit_transform(X)

        lookup = build_city_lookup(clean) if self.geography else None

        features = self._assemble(
            clean,
            lookup,
            processor.market_median_,
        )

        self.preprocessor_ = processor
        self.city_lookup_ = lookup

        self.feature_names_out_ = features.columns.to_numpy(copy=True)

        self.fitted_params_ = self.get_params(deep=False)

        return self

    def _assemble(
        self,
        clean: pd.DataFrame,
        lookup: pd.DataFrame | None,
        median: float,
    ) -> pd.DataFrame:
        """Combine selected feature groups into a numeric matrix."""

        parts = [
            build_shipment_features(
                clean,
                nonlinear=self.nonlinear,
            )
        ]

        if self.geography:
            parts.append(
                build_geographic_features(
                    clean,
                    lookup,
                )
            )

        if self.calendar != "none":
            parts.append(
                build_calendar_features(
                    clean,
                    encoding=self.calendar,
                )
            )

        if self.market != "none":
            parts.append(
                build_market_features(
                    clean,
                    market_median=median,
                    include_flag=self.market == "flagged",
                )
            )

        result = pd.concat(
            parts,
            axis=1,
            verify_integrity=True,
        )

        if not result.index.equals(clean.index) or not np.isfinite(result.to_numpy()).all():
            raise ValueError("Invalid feature values or row alignment.")

        return result

    def get_feature_names_out(
        self,
        input_features=None,
    ) -> np.ndarray:
        """Return the ordered feature names learned during fitting."""

        check_is_fitted(
            self,
            "feature_names_out_",
        )

        if self.get_params(deep=False) != self.fitted_params_:
            raise ValueError("Configuration changed. Refit the transformer.")

        return self.feature_names_out_.copy()

    def transform(
        self,
        X: pd.DataFrame,
    ) -> pd.DataFrame:
        """Transform incoming shipments using fitted training statistics."""

        expected = self.get_feature_names_out()

        clean = self.preprocessor_.transform(X)

        result = self._assemble(
            clean,
            self.city_lookup_,
            self.preprocessor_.market_median_,
        )

        if not result.columns.equals(pd.Index(expected)):
            raise ValueError("Feature schema changed after fitting.")

        return result
