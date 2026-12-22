"""Model registry contracts with synthetic shipments and no assessment files."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone, is_regressor
from sklearn.exceptions import NotFittedError
from threadpoolctl import threadpool_limits

from freight_rate.model_registry import CANDIDATES, build_candidate


@pytest.fixture
def shipments():
    rng = np.random.default_rng(42)
    n = 140
    miles = rng.uniform(100, 2000, n)
    x = pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=n),
            "distance": miles,
            "equipment": rng.choice(["Dry Van", "Flatbed", "Reefer"], n),
            "weight": rng.integers(10000, 40000, n),
            "market_index": rng.uniform(0.8, 1.3, n),
        }
    )
    for side in ("pickup", "delivery"):
        x[side] = [f"{side}-{i}" for i in range(n)]
        x[f"{side}_lat"] = rng.uniform(30, 46, n)
        x[f"{side}_lon"] = rng.uniform(-118, -80, n)
    return x, pd.Series(1000 + 2 * miles + rng.uniform(-800, 800, n), index=x.index)


@pytest.mark.parametrize("key", CANDIDATES)
def test_fresh_candidate(key):
    first = build_candidate(key)
    assert first is not build_candidate(key)
    assert is_regressor(first)
    assert clone(first).candidate == key
    with pytest.raises(NotFittedError):
        first.predict(pd.DataFrame())


@pytest.mark.parametrize("key", CANDIDATES)
def test_price_units_and_input_contract(key, shipments):
    x, y = shipments
    with threadpool_limits(limits=1):
        model = build_candidate(key).fit(x, y)
        probe = x.iloc[:7].copy()
        original = model.predict(probe)
        assert original.shape == (7,)
        assert np.isfinite(original).all()
        polluted = probe.assign(posted_rate=-1, quote_signal=9999, load_id="unused")
        np.testing.assert_allclose(model.predict(polluted), original)
        raw = model.pipeline_.predict(probe)
        expected = raw * probe.distance.to_numpy() if "/rpm/" in key else raw
        np.testing.assert_allclose(original, expected)
        if key.startswith("F05"):
            minimal = probe[["pickup", "delivery", "distance", "equipment", "weight", "date"]]
            np.testing.assert_allclose(model.predict(minimal), original)
            np.testing.assert_allclose(model.predict(probe.assign(market_index=99)), original)
            other = build_candidate(key).fit(x.assign(market_index=99), y)
            np.testing.assert_allclose(other.predict(minimal), original)
        else:
            with pytest.raises(ValueError, match="market_index"):
                model.predict(probe.drop(columns="market_index"))


def test_bad_candidate():
    with pytest.raises(ValueError, match="Unknown candidate"):
        build_candidate("F05/price/unknown")


def test_invalid_target(shipments):
    x, y = shipments
    model = build_candidate("F05/rpm/OLS")
    with pytest.raises(ValueError, match="index"):
        model.fit(x, y.iloc[::-1])
    with pytest.raises(ValueError, match="positive"):
        model.fit(x, -y)


def test_refit_required(shipments):
    x, y = shipments
    model = build_candidate("F05/rpm/OLS").fit(x, y)
    model.set_params(candidate="F05/price/OLS")
    with pytest.raises(ValueError, match="Refit"):
        model.predict(x)
