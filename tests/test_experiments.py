"""Exercise chronological evaluation without shipment files or saved artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin

from freight_rate.baselines import FreightBaselineRegressor
from freight_rate.experiments import run_experiments

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "validation.yaml"


@pytest.fixture
def shipments():
    dates = pd.date_range("2025-01-01", "2025-10-31")
    # Extra March loads make shipment-weighted and equal-fold MAE distinguishable.
    dates = dates.append(pd.date_range("2025-03-01", "2025-03-30"))
    return (
        pd.DataFrame(
            {
                "load_id": [f"test-{i}" for i in range(len(dates))],
                "date": dates,
                "distance": np.arange(len(dates)) + 10.0,
                "pickup": "A",
                "delivery": "B",
                "pickup_lat": 35.0,
                "pickup_lon": -80.0,
                "delivery_lat": 41.0,
                "delivery_lon": -81.0,
                "equipment": "Dry Van",
                "weight": 31000.0,
                "market_index": 1.0,
                "quote_signal": -9999.0,
                "posted_rate": 100.0 * dates.month**2,
                "sensitive_extra": 1,
            }
        )
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )


class Probe(RegressorMixin, BaseEstimator):
    def __init__(self, mode="valid"):
        self.mode = mode

    def fit(self, X, y):
        assert not hasattr(self, "value_")
        assert X.index.equals(y.index)
        assert {"posted_rate", "load_id", "quote_signal", "sensitive_extra"}.isdisjoint(X)
        self.value_ = float(y.median())
        return self

    def predict(self, X):
        assert {"posted_rate", "load_id", "quote_signal", "sensitive_extra"}.isdisjoint(X)
        if self.mode == "matrix":
            return np.ones((len(X), 1))
        if self.mode == "short":
            return np.ones(len(X) - 1)
        if self.mode == "nan":
            return np.full(len(X), np.nan)
        if self.mode == "reversed":
            return pd.Series(self.value_, index=X.index[::-1])
        return pd.Series(self.value_, index=X.index)


@pytest.fixture
def result(shipments):
    probe = Probe()
    output = run_experiments(
        shipments, CONFIG, {"probe": probe, "rpm": FreightBaselineRegressor("median_rpm")}
    )
    assert not hasattr(probe, "value_")
    return output


def test_fold_membership_and_training_only_medians(shipments, result):
    pred = result.predictions
    assert not pred.duplicated(["model", "load_id"]).any()
    assert len(result.folds) == 6
    for number, start in enumerate((3, 5, 7), 1):
        train = shipments.date.dt.month.lt(start)
        expected = shipments.loc[shipments.date.dt.month.isin([start, start + 1]), "load_id"]
        rows = pred.loc[pred.fold.eq(f"Fold {number}")]
        for model in ("probe", "rpm"):
            assert set(rows.loc[rows.model.eq(model), "load_id"]) == set(expected)
        np.testing.assert_allclose(
            rows.loc[rows.model.eq("probe"), "predicted_rate"],
            shipments.loc[train, "posted_rate"].median(),
        )


def test_weighted_metrics_and_gap(result):
    for name, rows in result.predictions.groupby("model"):
        error = rows.predicted_rate - rows.posted_rate
        np.testing.assert_allclose(rows.error, error)
        np.testing.assert_allclose(rows.absolute_error, error.abs())
        score = result.leaderboard.set_index("model").loc[name]
        assert score.n == len(rows)
        assert score.mae == pytest.approx(error.abs().mean())
        assert score.mean_bias == pytest.approx(error.mean())
        assert score.rmse == pytest.approx(np.sqrt((error**2).mean()))
        folds = result.folds.loc[result.folds.model.eq(name)]
        np.testing.assert_allclose(folds.mae_gap, folds.eval_mae - folds.train_mae)
        assert score.worst_fold_mae == pytest.approx(folds.eval_mae.max())
        assert not np.isclose(score.mae, folds.eval_mae.mean())
    assert result.leaderboard.mae.is_monotonic_increasing


def test_holdout_and_order_invariance(shipments, result):
    changed = shipments.sample(frac=1, random_state=8).copy()
    changed.loc[changed.date.dt.month.ge(9), ["posted_rate", "distance"]] = np.nan
    again = run_experiments(
        changed, CONFIG, {"probe": Probe(), "rpm": FreightBaselineRegressor("median_rpm")}
    )
    keys = ["model", "load_id"]
    pd.testing.assert_frame_equal(
        result.predictions.set_index(keys).sort_index(),
        again.predictions.set_index(keys).sort_index(),
    )


@pytest.mark.parametrize("mode", ["short", "matrix", "nan", "reversed"])
def test_bad_predictions(shipments, mode):
    with pytest.raises(ValueError, match="prediction|Prediction"):
        run_experiments(shipments, CONFIG, {"invalid": Probe(mode)})


def test_empty_registry(shipments):
    with pytest.raises(ValueError, match="estimator"):
        run_experiments(shipments, CONFIG, {})


@pytest.mark.parametrize("prefix", ["", "../escape", "a/b", "a.b", "a b"])
def test_unsafe_prefix(result, tmp_path, prefix):
    with pytest.raises(ValueError, match="prefix"):
        result.save(tmp_path, prefix)
    assert not list(tmp_path.iterdir())


def test_csv_roundtrip(result, tmp_path):
    folder = tmp_path / "metrics"
    result.save(folder, "trial_1")
    sentinel = folder / "other.csv"
    sentinel.write_text("preserve", encoding="utf-8")
    result.save(folder, "trial_1")
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    for key in ("predictions", "folds", "leaderboard"):
        saved = pd.read_csv(folder / f"trial_1_{key}.csv")
        source = getattr(result, key)
        assert list(saved) == list(source)
        assert len(saved) == len(source)
        assert saved.model.tolist() == source.model.tolist()
        if key == "predictions":
            assert saved.load_id.tolist() == source.load_id.tolist()
            np.testing.assert_allclose(saved.predicted_rate, source.predicted_rate)
