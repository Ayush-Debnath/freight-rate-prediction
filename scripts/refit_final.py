"""Fit the frozen FR-007 primaries and audit them in memory before serialization."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from check_prediction_strategy import EXPECTED, check
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LinearRegression
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS
from freight_rate.model_registry import build_candidate


def training_data(dev):
    if len(dev) != 48000 or dev.load_id.isna().any() or not dev.load_id.is_unique:
        raise ValueError("Expected 48,000 distinct labeled shipment IDs.")
    dates = pd.to_datetime(dev.date)
    if dates.isna().any() or set(dates) != set(pd.date_range("2025-01-01", "2025-10-31")):
        raise ValueError("Development calendar must span January to October 2025.")
    data = dev.set_index("load_id", verify_integrity=True)
    if set(INPUTS) & {"load_id", "posted_rate", "quote_signal", "predicted_rate"}:
        raise ValueError("Unexpected feature in training allowlist.")
    x = data[INPUTS].copy()
    y = data.posted_rate.astype(float)
    if not np.isfinite(y).all() or y.le(0).any():
        raise ValueError("Invalid development price.")
    return x, y


def audit(track, candidate, x, y):
    pipe = candidate.pipeline_
    estimator = pipe.named_steps["model"]
    scaler = pipe.named_steps["scale"]
    rpm = track == "december"
    names = candidate.feature_names_
    width = 21 if rpm else 20
    if (
        candidate.fitted_candidate_ != EXPECTED[track]
        or len(names) != width
        or len(set(names)) != width
    ):
        raise ValueError("Unexpected model or feature schema.")
    if ("market_miles" in names) != (not rpm) or any(
        n.startswith("weekday_") for n in names
    ) != rpm:
        raise ValueError("Unexpected market or weekday encoding.")
    if not np.all(np.asarray(scaler.n_samples_seen_) == len(x)):
        raise ValueError("Scaler coverage mismatch.")
    if rpm:
        if not isinstance(estimator, LinearRegression) or estimator.rank_ != width:
            raise ValueError("Expected full-rank RPM OLS.")
    elif not isinstance(estimator, ElasticNet) or (estimator.alpha, estimator.l1_ratio) != (
        0.001,
        0.95,
    ):
        raise ValueError("Unexpected validation estimator.")
    inputs = x.drop(columns="market_index") if rpm else x
    transformed = pipe.named_steps["features"].transform(inputs)
    if tuple(transformed.columns) != names or not transformed.index.equals(y.index):
        raise ValueError("Training rows or columns changed.")
    z = scaler.transform(transformed)
    coef = np.asarray(estimator.coef_, dtype=float)
    if coef.shape != (width,) or not np.isfinite(np.r_[coef, estimator.intercept_]).all():
        raise ValueError("Invalid fitted parameters.")
    manual = z @ coef + estimator.intercept_
    if rpm:
        manual *= x.distance.to_numpy(dtype=float)
    predicted = candidate.predict(inputs)
    np.testing.assert_allclose(predicted, manual, rtol=1e-10, atol=1e-7)
    if not np.isfinite(predicted).all() or (predicted <= 0).any():
        raise ValueError("Nonfinite or nonpositive fitted shipment price.")
    errors = predicted - y.to_numpy()
    prep = pipe.named_steps["features"].preprocessor_
    stats = {
        "track": track,
        "model": candidate.fitted_candidate_,
        "rows": len(y),
        "features": width,
        "target_unit": "USD/mile" if rpm else "USD",
        "intercept": estimator.intercept_,
        "market_median_used": None if rpm else prep.market_median_,
        "iterations": getattr(estimator, "n_iter_", None),
        "ols_rank": getattr(estimator, "rank_", None),
        "train_mae_usd": np.abs(errors).mean(),
        "train_rmse_usd": np.sqrt(np.mean(errors**2)),
        "train_bias_usd": errors.mean(),
        "min_usd": predicted.min(),
        "max_usd": predicted.max(),
    }
    params = pd.DataFrame(
        {
            "track": track,
            "model": candidate.fitted_candidate_,
            "feature": names,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "standardized_coefficient": coef,
            "target_unit": stats["target_unit"],
        }
    )
    return stats, params


def refit(dev):
    x, y = training_data(dev)
    models, rows, parameters = {}, [], []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for track, name in EXPECTED.items():
            model = build_candidate(name).fit(x, y)
            stats, params = audit(track, model, x, y)
            models[track] = model
            rows.append(stats)
            parameters.append(params)
    return models, pd.DataFrame(rows), pd.concat(parameters, ignore_index=True)


def main():
    root = Path(__file__).resolve().parents[1]
    check(root)
    dev = load_datasets(load_config(root)).development
    _, summary, parameters = refit(dev)
    directory = root / "artifacts/metrics"
    summary.to_csv(directory / "fr008_refit_summary.csv", index=False)
    parameters.to_csv(directory / "fr008_refit_parameters.csv", index=False)
    print("In-sample diagnostics only. All price errors in USD.")
    print(summary.round(5).to_string(index=False, na_rep="-"))
    print("[PASS] Both models verified in memory. No saved models or submission predictions.")


if __name__ == "__main__":
    main()
