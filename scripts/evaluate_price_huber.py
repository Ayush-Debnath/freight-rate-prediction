"""FR-011 direct USD Huber regression on the unchanged standardized F10 design."""

from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_distance import compare, report
from sklearn.linear_model import HuberRegressor

# The shared scoring helper uses the prefix to identify the comparison baseline.
NAME = "EN_huber"


def unchanged(frame):
    if frame.shape[1] != 20 or not frame.columns.is_unique or "market_miles" not in frame:
        raise ValueError("Expected the 20 original F10 columns including market_miles.")
    return frame


def historical_delta(frame, path):
    """Check whether the FR-006 Huber forecasts agree, without changing the new fit."""
    old = pd.read_csv(
        path,
        parse_dates=["date"],
        dtype={"load_id": str},
        usecols=["load_id", "date", "model", "posted_rate", "predicted_rate"],
    )
    old = old.loc[old.model.eq("F10/price/Huber") & old.date.between("2025-05-01", "2025-08-31")]
    old = old.set_index("load_id", verify_integrity=True)
    if not frame.index.is_unique or set(frame.index) != set(old.index):
        raise ValueError("FR-006 Huber shipment mismatch.")
    old = old.loc[frame.index]
    np.testing.assert_array_equal(old.date.to_numpy(), frame.date.to_numpy())
    np.testing.assert_allclose(old.posted_rate, frame.actual, rtol=0, atol=1e-8)
    if not np.isfinite(old.predicted_rate).all():
        raise ValueError("Invalid FR-006 prices.")
    return float((old.predicted_rate - frame[NAME]).abs().max())


def run(dev, root):
    huber = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=5000)
    frame = compare(dev, root, unchanged, NAME, estimator=huber)
    print("EN_huber is direct-price Huber. EN identifies its baseline only.")
    path = root / "artifacts/metrics/fr006_robust_predictions.csv"
    if path.is_file():
        delta = historical_delta(frame, path)
        print(f"Maximum absolute change from FR-006 Huber: USD {delta:.8f}")
        if delta > 1e-4:
            print("FR-006 forecasts differ. Check solver settings and environment.")
    else:
        print("FR-006 robust predictions unavailable. Historical comparison skipped.")
    report(frame, root, "price_huber")
    for period, rows in frame.groupby("period", sort=False):
        gain = (rows.EN - rows.actual).abs() - (rows[NAME] - rows.actual).abs()
        print(f"{period} | Huber MAE gain versus EN: USD {gain.mean():+.4f}")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
