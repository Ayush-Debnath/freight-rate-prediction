"""Small, hand-checkable examples for the three reference estimators."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_regressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression

from freight_rate.baselines import BASELINES, FreightBaselineRegressor


@pytest.fixture
def sample():
    frame = pd.DataFrame({"distance": [100, 250, 400]}, index=["c", "b", "a"])
    return frame, pd.Series([350.0, 650.0, 950.0], index=frame.index)


@pytest.mark.parametrize(
    "strategy,intercept,slope",
    [("median_rate", 650, 0), ("median_rpm", 0, 2.6), ("distance_ols", 150, 2)],
)
def test_reference_equations(sample, strategy, intercept, slope):
    x, y = sample
    model = FreightBaselineRegressor(strategy)
    assert is_regressor(model)
    assert model.fit(x, y) is model
    assert model.intercept_ == pytest.approx(intercept)
    assert model.slope_ == pytest.approx(slope)
    probe = pd.DataFrame({"distance": [600, 10, 25.25]})
    np.testing.assert_allclose(model.predict(probe), intercept + slope * probe.distance)
    copy = clone(model)
    assert copy.strategy == strategy
    with pytest.raises(NotFittedError):
        copy.predict(probe)


def test_median_of_individual_rates(sample):
    x, _ = sample
    fitted = FreightBaselineRegressor("median_rpm").fit(x, [500, 500, 400])
    assert fitted.slope_ == pytest.approx(2.0)
    fitted.fit(x, [300, 250, 8000])
    assert fitted.slope_ == pytest.approx(3.0)


def test_regression_noncollinear(sample):
    x, _ = sample
    y = [350, 700, 820]
    fitted = FreightBaselineRegressor("distance_ols").fit(x, y)
    reference = LinearRegression().fit(x, y)
    np.testing.assert_allclose(fitted.predict(x), reference.predict(x))


@pytest.mark.parametrize("strategy", list(BASELINES.values()))
def test_ignore_unrelated_columns_and_preserve_order(sample, strategy):
    x, y = sample
    original = x.copy()
    model = FreightBaselineRegressor(strategy).fit(x.assign(posted_rate=-1), y)
    pred = model.predict(x)
    probe = x.iloc[::-1].assign(quote_signal=np.nan, posted_rate=99999)
    np.testing.assert_allclose(model.predict(probe), pred[::-1])
    pd.testing.assert_frame_equal(x, original)


@pytest.mark.parametrize("bad", [0, -1, np.nan, np.inf, -np.inf])
def test_invalid_values(sample, bad):
    x, y = sample
    invalid = x.assign(distance=[100, bad, 300])
    with pytest.raises(ValueError):
        FreightBaselineRegressor().fit(invalid, y)
    with pytest.raises(ValueError):
        FreightBaselineRegressor().fit(x, [300, bad, 500])
    model = FreightBaselineRegressor().fit(x, y)
    with pytest.raises(ValueError):
        model.predict(invalid)


@pytest.mark.parametrize("bad", [[], [100, 200], [[100], [200], [300]]])
def test_target_dimensions(sample, bad):
    with pytest.raises(ValueError):
        FreightBaselineRegressor().fit(sample[0], bad)


def test_reject_target_reordering(sample):
    x, y = sample
    with pytest.raises(ValueError, match="indexes"):
        FreightBaselineRegressor().fit(x, y.iloc[::-1])


def test_distance_schema(sample):
    x, y = sample
    for bad in (x.iloc[:0], x.rename(columns={"distance": "km"}), pd.concat([x, x], axis=1)):
        with pytest.raises(ValueError):
            FreightBaselineRegressor().fit(bad, y)
    with pytest.raises(TypeError):
        FreightBaselineRegressor().fit(x.to_numpy(), y)


def test_strategy_change_requires_refit(sample):
    x, y = sample
    with pytest.raises(ValueError, match="Unknown"):
        FreightBaselineRegressor("unknown").fit(x, y)
    model = FreightBaselineRegressor().fit(x, y).set_params(strategy="median_rpm")
    with pytest.raises(ValueError, match="Refit"):
        model.predict(x)
    np.testing.assert_allclose(model.fit(x, y).predict(x), 2.6 * x.distance)
