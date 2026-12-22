"""Regression metric and error-sign contracts."""

import numpy as np
import pandas as pd
import pytest

from freight_rate.metrics import generalization_gaps, regression_metrics

pytestmark = pytest.mark.unit


def test_known_prices():
    actual = pd.Series([100, 200, 300, 400], index=list("abcd"))
    predicted = pd.Series([110, 180, 330, 320], index=actual.index)
    assert regression_metrics(actual, predicted) == pytest.approx(
        {
            "n": 4,
            "mae": 35,
            "rmse": np.sqrt(1950),
            "r2": 0.844,
            "wape_pct": 14,
            "median_ae": 25,
            "p95_ae": 72.5,
            "mean_bias": -15,
            "within_10_pct": 75,
            "nonpositive_predictions": 0,
        }
    )


def test_tolerance_includes_both_boundaries():
    result = regression_metrics(pd.Series([100] * 4), pd.Series([90, 110, 89.99, 110.01]))
    assert result["within_10_pct"] == 50


@pytest.mark.parametrize("rates", [[100], [100, 100]])
def test_constant_target(rates):
    actual = pd.Series(rates)
    result = regression_metrics(actual, actual)
    assert result["r2"] is None
    assert generalization_gaps(result, result)["r2_gap"] is None


def test_invalid_predictions_are_counted_without_clipping():
    result = regression_metrics(pd.Series([100, 200]), pd.Series([-10, 0]))
    assert result["nonpositive_predictions"] == 2
    assert result["mae"] == 155
    assert result["mean_bias"] == -155
    assert result["r2"] < 0


@pytest.mark.parametrize("bad", [0, -10, np.inf, np.nan])
def test_invalid_actual(bad):
    with pytest.raises(ValueError):
        regression_metrics(pd.Series([bad]), pd.Series([100]))


@pytest.mark.parametrize("bad", [np.inf, -np.inf, np.nan, pd.NA])
def test_invalid_forecast(bad):
    with pytest.raises(ValueError):
        regression_metrics(pd.Series([100]), pd.Series([bad], dtype="Float64"))


@pytest.mark.parametrize("ids", [["b", "a"], ["a"], ["a", "c"], ["a", "a"]])
def test_wrong_prediction_index(ids):
    actual = pd.Series([100, 200], index=["a", "b"])
    with pytest.raises(ValueError):
        regression_metrics(actual, pd.Series(100, index=ids))


def test_duplicate_actual_ids():
    values = pd.Series([100, 200], index=["a", "a"])
    with pytest.raises(ValueError, match="unique"):
        regression_metrics(values, values)


def test_empty_series():
    empty = pd.Series(dtype=float)
    with pytest.raises(ValueError, match="empty"):
        regression_metrics(empty, empty)


def test_unindexed_predictions():
    with pytest.raises(TypeError):
        regression_metrics(pd.Series([100]), np.array([100]))


def test_gap_signs_and_denominators():
    train = {"mae": 20, "rmse": 40, "r2": 0.9}
    evaluation = {"mae": 15, "rmse": 50, "r2": 0.8}
    assert generalization_gaps(train, evaluation) == pytest.approx(
        {
            "mae_gap": -5,
            "mae_gap_pct": -25,
            "rmse_gap": 10,
            "rmse_gap_pct": 25,
            "r2_gap": 0.1,
        }
    )


def test_perfect_training():
    y = pd.Series([100, 200])
    train = regression_metrics(y, y)
    assert train["r2"] == 1
    assert train["mae"] == train["rmse"] == 0
    gaps = generalization_gaps(train, regression_metrics(y, y + 20))
    assert gaps["mae_gap_pct"] is None
    assert gaps["rmse_gap_pct"] is None
    assert gaps["mae_gap"] == 20


@pytest.mark.parametrize("bad", [None, -1, np.nan, np.inf])
def test_bad_error_for_gap(bad):
    train = {"mae": 20, "rmse": 40, "r2": 0.9}
    with pytest.raises(ValueError):
        generalization_gaps(train, {**train, "rmse": bad})
