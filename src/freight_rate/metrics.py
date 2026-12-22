"""Regression metrics and generalization diagnostics for freight pricing."""

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

MetricValue = float | int | None


def regression_metrics(
    actual: pd.Series,
    predicted: pd.Series,
) -> dict[str, MetricValue]:
    """Calculate shipment-level freight pricing metrics.

    Actual and predicted rates must use identical unique indices.

    Positive bias indicates overprediction.
    Negative bias indicates underprediction.

    R-squared is undefined for constant observed targets.
    """

    if not isinstance(actual, pd.Series) or not isinstance(predicted, pd.Series):
        raise TypeError("Actual and predicted values must be pandas Series.")

    if actual.empty or predicted.empty:
        raise ValueError("Actual and predicted values cannot be empty.")

    if not actual.index.is_unique or not predicted.index.is_unique:
        raise ValueError("Actual and predicted indices must be unique.")

    if not actual.index.equals(predicted.index):
        raise ValueError("Actual and predicted indices must match in the same order.")

    y_true = actual.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    y_pred = predicted.to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    if not np.isfinite(y_true).all():
        raise ValueError("Actual rates must contain only finite values.")

    if not np.isfinite(y_pred).all():
        raise ValueError("Predicted rates must contain only finite values.")

    if (y_true <= 0).any():
        raise ValueError("Actual freight rates must be strictly positive.")

    errors = y_pred - y_true

    absolute_errors = np.abs(errors)

    mae = float(absolute_errors.mean())

    rmse = float(np.sqrt(np.mean(errors**2)))

    r2 = float(r2_score(y_true, y_pred)) if np.ptp(y_true) > 0 else None

    wape = float(100 * absolute_errors.sum() / y_true.sum())

    median_ae = float(np.median(absolute_errors))

    p95_ae = float(np.quantile(absolute_errors, 0.95))

    mean_bias = float(errors.mean())

    within_10_pct = float(100 * np.mean(absolute_errors <= 0.10 * y_true))

    nonpositive_predictions = int((y_pred <= 0).sum())

    return {
        "n": len(y_true),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "wape_pct": wape,
        "median_ae": median_ae,
        "p95_ae": p95_ae,
        "mean_bias": mean_bias,
        "within_10_pct": within_10_pct,
        "nonpositive_predictions": nonpositive_predictions,
    }


def generalization_gaps(
    train_metrics: dict[str, MetricValue],
    evaluation_metrics: dict[str, MetricValue],
) -> dict[str, float | None]:
    """Compare training and out-of-time evaluation performance.

    Positive error gaps indicate higher evaluation error.
    Positive R-squared gaps indicate lower evaluation R-squared.
    """

    train_mae = train_metrics["mae"]
    evaluation_mae = evaluation_metrics["mae"]

    train_rmse = train_metrics["rmse"]
    evaluation_rmse = evaluation_metrics["rmse"]

    train_r2 = train_metrics["r2"]
    evaluation_r2 = evaluation_metrics["r2"]

    required_errors = (
        train_mae,
        evaluation_mae,
        train_rmse,
        evaluation_rmse,
    )

    if any(value is None for value in required_errors):
        raise ValueError("MAE and RMSE must be defined for both partitions.")

    if not all(np.isfinite(value) and value >= 0 for value in required_errors):
        raise ValueError("MAE and RMSE must be finite and non-negative.")

    mae_gap = float(evaluation_mae - train_mae)

    rmse_gap = float(evaluation_rmse - train_rmse)

    mae_gap_pct = float(100 * mae_gap / train_mae) if train_mae > 0 else None

    rmse_gap_pct = float(100 * rmse_gap / train_rmse) if train_rmse > 0 else None

    r2_gap = (
        float(train_r2 - evaluation_r2)
        if train_r2 is not None and evaluation_r2 is not None
        else None
    )

    return {
        "mae_gap": mae_gap,
        "mae_gap_pct": mae_gap_pct,
        "rmse_gap": rmse_gap,
        "rmse_gap_pct": rmse_gap_pct,
        "r2_gap": r2_gap,
    }
