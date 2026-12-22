"""Reference regressors for positive freight rates, using only distance."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.utils.validation import check_is_fitted

BASELINES = {
    "Historical Median": "median_rate",
    "Median RPM": "median_rpm",
    "Distance Regression": "distance_ols",
}


def _distance(X: pd.DataFrame) -> np.ndarray:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a shipment DataFrame.")
    if X.empty or not X.columns.is_unique or "distance" not in X:
        raise ValueError("Provide rows with one distance column.")
    miles = X["distance"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(miles).all() or (miles <= 0).any():
        raise ValueError("Distance must be positive and finite.")
    return miles


class FreightBaselineRegressor(RegressorMixin, BaseEstimator):
    """Fit a constant price, a constant rate per mile, or a line with intercept.

    Inputs are shipment DataFrames. Other columns are ignored, including targets.
    Predictions follow input order. No rounding or clipping is applied.
    """

    def __init__(self, strategy: str = "median_rate"):
        self.strategy = strategy

    def fit(self, X: pd.DataFrame, y):
        """Learn the intercept and slope from the current training partition."""
        if self.strategy not in BASELINES.values():
            raise ValueError(f"Unknown baseline strategy: {self.strategy!r}")
        miles = _distance(X)
        if isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("Shipment and target indexes must match in order.")
        rates = np.asarray(y, dtype=float)
        if rates.shape != miles.shape:
            raise ValueError("Expected one target per shipment in a 1D array.")
        if not np.isfinite(rates).all() or (rates <= 0).any():
            raise ValueError("Training rates must be positive and finite.")

        if self.strategy == "median_rate":
            intercept, slope = np.median(rates), 0.0
        elif self.strategy == "median_rpm":
            intercept, slope = 0.0, np.median(rates / miles)
        else:
            model = LinearRegression().fit(miles[:, None], rates)
            intercept, slope = model.intercept_, model.coef_[0]

        if not np.isfinite([intercept, slope]).all():
            raise ValueError("Non-finite fitted parameters.")
        self.intercept_ = float(intercept)
        self.slope_ = float(slope)
        self.strategy_ = self.strategy
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one unrounded price per input row."""
        check_is_fitted(self, ["intercept_", "slope_", "strategy_"])
        if self.strategy != self.strategy_:
            raise ValueError("Strategy changed. Refit before predicting.")
        predictions = self.intercept_ + self.slope_ * _distance(X)
        if not np.isfinite(predictions).all():
            raise ValueError("Non-finite predictions.")
        return predictions
