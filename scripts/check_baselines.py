"""Reproduce the three FR-006 development benchmarks without scoring the holdout."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.exceptions import NotFittedError

from freight_rate.baselines import BASELINES, FreightBaselineRegressor
from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.metrics import regression_metrics
from freight_rate.splits import build_split_plan

EXPECTED_MAE = {
    "Historical Median": 1143.525988,
    "Median RPM": 239.107058,
    "Distance Regression": 200.245609,
}


def check_inputs():
    """Exercise the public estimator interface with synthetic inputs."""
    X = pd.DataFrame({"distance": [1.0, 2.0, 4.0]}, index=["c", "a", "b"])
    y = pd.Series([5.0, 7.0, 11.0], index=X.index)
    expected = {
        "median_rate": [7.0, 7.0, 7.0],
        "median_rpm": [3.5, 7.0, 14.0],
        "distance_ols": [5.0, 7.0, 11.0],
    }
    for strategy, values in expected.items():
        model = FreightBaselineRegressor(strategy).fit(X, y)
        np.testing.assert_allclose(model.predict(X), values)
        with np.testing.assert_raises(NotFittedError):
            clone(model).predict(X)
        with np.testing.assert_raises(ValueError):
            clone(model).fit(X, y.iloc[::-1])
        for bad in [0.0, -1.0, np.nan, np.inf]:
            with np.testing.assert_raises(ValueError):
                model.predict(X.assign(distance=bad))
            with np.testing.assert_raises(ValueError):
                clone(model).fit(X, [5.0, bad, 11.0])
        model.set_params(strategy="changed")
        with np.testing.assert_raises(ValueError):
            model.predict(X)
    with np.testing.assert_raises(ValueError):
        FreightBaselineRegressor("unknown").fit(X, y)
    print("[PASS] Synthetic examples, input validation and cloning.")


def verify(dev, plan):
    dates = pd.to_datetime(dev["date"])
    expected_ids = set(dev.loc[dates.between("2025-03-01", "2025-08-31"), "load_id"])
    assert len(expected_ids) == 29222
    parts = []
    for fold in plan.folds:
        train_dates = dates.iloc[fold.train_idx]
        eval_dates = dates.iloc[fold.eval_idx]
        assert train_dates.max() < eval_dates.min()
        assert eval_dates.max() < pd.Timestamp("2025-09-01")
        train = dev.iloc[fold.train_idx].set_index("load_id", verify_integrity=True)
        evaluation = dev.iloc[fold.eval_idx].set_index("load_id", verify_integrity=True)
        assert train.index.intersection(evaluation.index).empty
        X = train.drop(columns="posted_rate")
        Z = evaluation.drop(columns="posted_rate")
        scores = evaluation[["posted_rate"]].copy()
        for name, strategy in BASELINES.items():
            model = FreightBaselineRegressor(strategy).fit(X, train["posted_rate"])
            scores[name] = model.predict(Z)
            altered = Z.iloc[::-1].assign(quote_signal=-100.0, posted_rate=999.0)
            np.testing.assert_allclose(model.predict(altered), scores[name].to_numpy()[::-1])
            np.testing.assert_allclose(model.predict(Z[["distance"]]), scores[name])
        parts.append(scores)
        errors = scores[list(BASELINES)].sub(scores["posted_rate"], axis=0)
        print(f"{fold.name} | {len(scores):,} shipments | MAE (USD)")
        print(errors.abs().mean().round(4).to_string())

    pooled = pd.concat(parts, verify_integrity=True)
    assert set(pooled.index) == expected_ids
    results = pd.DataFrame(
        {name: regression_metrics(pooled["posted_rate"], pooled[name]) for name in BASELINES}
    ).T
    print("\nPooled results")
    print(results.round(4).to_string())
    for name, expected in EXPECTED_MAE.items():
        np.testing.assert_allclose(results.loc[name, "mae"], expected, atol=1e-4, rtol=0)
    print("[PASS] All three references reproduced on 29,222 unique shipments.")


def main():
    root = Path(__file__).resolve().parents[1]
    check_inputs()
    dev = load_datasets(load_config(root)).development
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs" / "validation.yaml")
    verify(dev, plan)


if __name__ == "__main__":
    main()
