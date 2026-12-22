"""Recreate the six FR-006 finalists as independent estimators returning USD."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from xgboost import XGBRegressor

from freight_rate.experiments import INPUTS
from freight_rate.feature_pipeline import FreightFeatureTransformer

# Values are calendar encoding, market encoding and expected feature count.
DESIGNS = {
    "F10": ("none", "interaction", 20),
    "F08": ("cyclic", "interaction", 22),
    "F05": ("cyclic", "none", 21),
}
CANDIDATES = (
    "F10/price/EN-0.001-0.95",
    "F10/price/OLS",
    "F08/price/Ridge-1",
    "F05/rpm/OLS",
    "F05/price/OLS",
    "F05/rpm/XGB-L2",
)


def _learner(name):
    if name == "OLS":
        return LinearRegression()
    if name == "EN-0.001-0.95":
        return ElasticNet(
            alpha=0.001,
            l1_ratio=0.95,
            precompute=True,
            max_iter=100_000,
            tol=1e-7,
            selection="cyclic",
        )
    if name == "Ridge-1":
        return Ridge(alpha=1.0, solver="svd")
    if name == "XGB-L2":
        return XGBRegressor(
            n_estimators=250,
            learning_rate=0.05,
            random_state=42,
            n_jobs=2,
            objective="reg:squarederror",
            tree_method="hist",
            device="cpu",
            max_depth=4,
            min_child_weight=20,
            reg_lambda=1.0,
        )
    raise ValueError(f"Unsupported estimator {name!r}")


def _inputs(frame, design, *, training):
    if not isinstance(frame, pd.DataFrame) or frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty shipment DataFrame with unique columns.")
    if design != "F05" and "market_index" not in frame:
        raise ValueError("A market_index column is required for this design.")
    cols = [c for c in INPUTS if c in frame]
    # The shared preprocessor learns an unused market median at fit time.
    # No market feature is built for F05. Omit this field at inference.
    if not training and design == "F05" and "market_index" in cols:
        cols.remove("market_index")
    clean = frame.loc[:, cols].copy()
    if "distance" not in clean:
        raise ValueError("Missing distance.")
    miles = clean.distance.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(miles).all() or (miles <= 0).any():
        raise ValueError("Expected finite positive distance.")
    return clean, miles


class FreightCandidate(RegressorMixin, BaseEstimator):
    """Use development training frames with coordinates and the shared market column."""

    def __init__(self, candidate):
        self.candidate = candidate

    def fit(self, X, y):
        if self.candidate not in CANDIDATES:
            raise ValueError(f"Unknown candidate {self.candidate!r}")
        design, target, name = self.candidate.split("/")
        calendar, market, width = DESIGNS[design]
        frame, miles = _inputs(X, design, training=True)
        if isinstance(y, pd.Series) and not y.index.equals(frame.index):
            raise ValueError("Target index must match shipment order.")
        prices = np.asarray(y, dtype=float)
        if prices.shape != miles.shape or not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError("Expected one finite positive price per shipment.")
        features = FreightFeatureTransformer(
            nonlinear=True, geography=True, calendar=calendar, market=market
        )
        scale = "passthrough" if name == "XGB-L2" else StandardScaler()
        pipeline = Pipeline([("features", features), ("scale", scale), ("model", _learner(name))])
        pipeline.fit(frame, prices / miles if target == "rpm" else prices)
        names = pipeline.named_steps["features"].get_feature_names_out()
        if len(names) != width or len(set(names)) != width:
            raise ValueError("Unexpected feature schema.")
        self.pipeline_ = pipeline
        self.feature_names_ = tuple(names)
        self.fitted_candidate_ = self.candidate
        return self

    def predict(self, X):
        check_is_fitted(self, "pipeline_")
        if self.fitted_candidate_ != self.candidate:
            raise ValueError("Candidate changed. Refit before prediction.")
        design, target, _ = self.candidate.split("/")
        frame, miles = _inputs(X, design, training=False)
        predictions = self.pipeline_.predict(frame)
        if target == "rpm":
            predictions = predictions * miles
        if predictions.shape != miles.shape or not np.isfinite(predictions).all():
            raise ValueError("Invalid prediction shape or values.")
        return predictions


def build_candidate(candidate):
    """Return a fresh unfitted model for a known shortlist ID."""
    if candidate not in CANDIDATES:
        raise ValueError(f"Unknown candidate {candidate!r}")
    return FreightCandidate(candidate)
