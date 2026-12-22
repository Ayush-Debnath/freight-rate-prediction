"""FR-005 regression tests using synthetic shipments only."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from freight_rate.feature_pipeline import FreightFeatureTransformer
from freight_rate.features import (
    build_calendar_features,
    build_city_lookup,
    build_geographic_features,
    build_market_features,
    build_shipment_features,
)
from freight_rate.preprocessing import FreightPreprocessor


@pytest.fixture
def loads():
    return pd.DataFrame(
        {
            "pickup": ["A", "B", "A", "C", "B", "A"],
            "delivery": ["B", "C", "C", "A", "A", "B"],
            "pickup_lat": [35.0, 40.0, 35.0, 42.0, 40.0, 35.0],
            "pickup_lon": [-80.0, -90.0, -80.0, -75.0, -90.0, -80.0],
            "delivery_lat": [40.0, 42.0, 42.0, 35.0, 35.0, 40.0],
            "delivery_lon": [-90.0, -75.0, -75.0, -80.0, -80.0, -90.0],
            "date": pd.date_range("2025-01-06", periods=6).strftime("%Y-%m-%d"),
            "equipment": ["Dry Van", "Flatbed", "Reefer", "Dry Van", "Flatbed", "Reefer"],
            "distance": [360.0, 500.0, 800.0, 300.0, 600.0, 700.0],
            "weight": [32000.0, 35000.0, 28000.0, 30000.0, -900.0, np.nan],
            "market_index": [1.0, 1.2, 0.8, 1.4, np.nan, 0.0],
        },
        index=pd.Index(["f", "b", "a", "e", "d", "c"], name="load_id"),
    )


@pytest.fixture
def december(loads):
    cols = ["pickup", "delivery", "equipment", "weight", "distance"]
    frame = loads.iloc[[0] * 31][cols].reset_index(drop=True)
    frame["date"] = pd.date_range("2025-12-01", periods=31).strftime("%Y-%m-%d")
    frame["predicted_rate"] = np.nan
    return frame


def test_training_statistics_and_flags(loads):
    prep = FreightPreprocessor()
    clean = prep.fit_transform(loads)
    assert prep.weight_median_ == 31000
    assert prep.market_median_ == pytest.approx(1.1)
    assert prep.equipment_medians_ == {"Dry Van": 31000, "Flatbed": 35000, "Reefer": 28000}
    assert clean.weight.tolist() == [32000, 35000, 28000, 30000, 35000, 28000]
    assert clean.negative_weight.tolist() == [0, 0, 0, 0, 1, 0]
    assert clean.missing_weight.tolist() == [0, 0, 0, 0, 0, 1]
    assert clean.invalid_market.tolist() == [0, 0, 0, 0, 0, 1]
    assert clean.missing_market.tolist() == [0, 0, 0, 0, 1, 0]
    unseen = loads.iloc[:1].assign(equipment="Other", weight=0.0)
    row = prep.transform(unseen).iloc[0]
    assert row.weight == 31000 and row.zero_weight == 1


@pytest.mark.parametrize(
    "column,bad",
    [
        ("distance", 0),
        ("distance", -1),
        ("distance", np.nan),
        ("distance", np.inf),
        ("weight", np.inf),
        ("market_index", -np.inf),
    ],
)
def test_reject_bad_measurements(loads, column, bad):
    prep = FreightPreprocessor().fit(loads)
    with pytest.raises(ValueError):
        prep.transform(loads.assign(**{column: bad}))


@pytest.mark.parametrize("column", ["weight", "market_index"])
def test_no_valid_training_values(loads, column):
    with pytest.raises(ValueError):
        FreightPreprocessor().fit(loads.assign(**{column: np.nan}))


def test_shipment_values(loads):
    clean = FreightPreprocessor().fit_transform(loads)
    out = build_shipment_features(clean, nonlinear=True)
    assert out.Flatbed_miles.tolist() == [0, 500, 0, 0, 600, 0]
    assert out.Reefer_miles.tolist() == [0, 0, 800, 0, 0, 700]
    assert out.weight_delta.tolist() == [0, 3, -4, -2, 3, -4]
    assert out.weight_miles.tolist() == [0, 1500, -3200, -600, 1800, -2800]
    np.testing.assert_allclose(out.log_distance, np.log(loads.distance))
    np.testing.assert_allclose(out.sqrt_distance, np.sqrt(loads.distance))
    with pytest.raises(ValueError):
        build_shipment_features(clean.assign(equipment="Other"))


def test_geography_reconstruction_and_unseen_city(loads):
    lookup = build_city_lookup(loads)
    original = lookup.copy()
    partial = loads.iloc[:1].assign(pickup_lat=np.nan, delivery_lon=np.nan)
    result = build_geographic_features(partial, lookup)
    assert result.iloc[0].pickup_lat == 35
    assert result.iloc[0].delivery_lon_miles == -90 * 360
    unseen = partial.assign(pickup="D", pickup_lat=44.0, pickup_lon=-72.0)
    assert build_geographic_features(unseen, lookup).iloc[0].pickup_lat == 44
    with pytest.raises(ValueError):
        build_geographic_features(unseen.assign(pickup_lat=np.nan), lookup)
    pd.testing.assert_frame_equal(original, lookup)


@pytest.mark.parametrize(
    "field,value", [("pickup_lat", 91), ("delivery_lon", -181), ("pickup_lon", np.inf)]
)
def test_bad_coordinates(loads, field, value):
    with pytest.raises(ValueError):
        build_geographic_features(loads.assign(**{field: value}), build_city_lookup(loads))


def test_ambiguous_lookup(loads):
    loads.loc["f", "pickup_lat"] += 1
    with pytest.raises(ValueError):
        build_city_lookup(loads)


def test_weekday_order_and_cycle(december):
    weekday = build_calendar_features(december)
    np.testing.assert_array_equal(weekday.iloc[:7], np.vstack([np.zeros(6), 360 * np.eye(6)]))
    cyclic = build_calendar_features(december, encoding="cyclic")
    angle = np.arange(31) * 2 * np.pi / 7
    np.testing.assert_allclose(
        cyclic, 360 * np.column_stack([np.sin(angle), np.cos(angle)]), atol=1e-10
    )


@pytest.mark.parametrize("bad", [None, "bad-date", "2025-02-30"])
def test_bad_date(loads, bad):
    with pytest.raises(ValueError):
        build_calendar_features(loads.assign(date=bad))


@pytest.mark.parametrize("value", [None, np.nan, 0.0, -1.0])
def test_market_outage(loads, value):
    prep = FreightPreprocessor().fit(loads)
    source = (
        loads.drop(columns="market_index") if value is None else loads.assign(market_index=value)
    )
    clean = prep.transform(source)
    out = build_market_features(clean, market_median=prep.market_median_, include_flag=True)
    assert out.market_miles.eq(0).all()
    assert out.market_unavailable.eq(1).all()
    with pytest.raises(ValueError):
        build_market_features(clean, market_median=2.0)


def test_market_interaction(loads):
    prep = FreightPreprocessor()
    clean = prep.fit_transform(loads)
    out = build_market_features(clean, market_median=prep.market_median_, include_flag=True)
    np.testing.assert_allclose(out.market_miles, [-36, 50, -240, 90, 0, 0])
    assert out.market_unavailable.tolist() == [0, 0, 0, 0, 1, 1]


@pytest.mark.parametrize("nonlinear", [False, True])
@pytest.mark.parametrize("geography", [False, True])
@pytest.mark.parametrize("calendar", ["none", "weekday", "cyclic"])
@pytest.mark.parametrize("market", ["none", "interaction", "flagged"])
def test_configurations(loads, december, nonlinear, geography, calendar, market):
    transformer = FreightFeatureTransformer(
        nonlinear=nonlinear, geography=geography, calendar=calendar, market=market
    )
    train = transformer.fit_transform(loads)
    out = transformer.transform(december)
    names = [
        "distance",
        "Flatbed",
        "Flatbed_miles",
        "Reefer",
        "Reefer_miles",
        "weight_delta",
        "weight_miles",
        "missing_weight",
        "negative_weight",
    ]
    if nonlinear:
        names += ["log_distance", "sqrt_distance"]
    if geography:
        for col in ("pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"):
            names += [col, f"{col}_miles"]
        assert out.pickup_lat.eq(35).all() and out.delivery_lon.eq(-90).all()
    if calendar == "weekday":
        names += [f"weekday_{i}_miles" for i in range(1, 7)]
    elif calendar == "cyclic":
        names += ["weekday_sin_miles", "weekday_cos_miles"]
    if market != "none":
        names.append("market_miles")
        assert out.market_miles.eq(0).all()
    if market == "flagged":
        names.append("market_unavailable")
        assert out.market_unavailable.eq(1).all()
    assert transformer.get_feature_names_out().tolist() == names
    for matrix, source in [(train, loads), (out, december)]:
        assert matrix.columns.tolist() == names
        assert matrix.index.equals(source.index)
        assert np.isfinite(matrix.to_numpy()).all()
    assert train.dtypes.equals(out.dtypes)
    assert len(out.drop_duplicates()) == (1 if calendar == "none" else 7)
    assert december.predicted_rate.isna().all()


def test_fold_isolation_and_target_independence(loads):
    original = loads.copy(deep=True)
    transformer = FreightFeatureTransformer(geography=True, calendar="weekday", market="flagged")
    expected = transformer.fit_transform(loads)
    lookup = transformer.city_lookup_.copy()
    prep = transformer.preprocessor_
    medians = prep.equipment_medians_.copy()
    transformer.transform(loads.assign(weight=1e8, market_index=99.0))
    assert prep.equipment_medians_ == medians
    assert prep.weight_median_ == 31000
    assert prep.market_median_ == pytest.approx(1.1)
    pd.testing.assert_frame_equal(transformer.city_lookup_, lookup)
    extra = loads.assign(
        posted_rate=999.0, quote_signal=42.0, rate_per_mile=3.0, predicted_rate=1.0
    )
    pd.testing.assert_frame_equal(transformer.transform(extra.iloc[::-1]), expected.iloc[::-1])
    pd.testing.assert_frame_equal(
        clone(transformer).fit_transform(extra, extra.posted_rate), expected
    )
    pd.testing.assert_frame_equal(loads, original)


@pytest.mark.parametrize(
    "params,exception",
    [
        ({"market": "unknown"}, ValueError),
        ({"calendar": "month"}, ValueError),
        ({"nonlinear": "false"}, TypeError),
        ({"geography": 1}, TypeError),
    ],
)
def test_invalid_configuration(loads, params, exception):
    with pytest.raises(exception):
        FreightFeatureTransformer(**params).fit(loads)


def test_clone_and_refit(loads):
    transformer = FreightFeatureTransformer().fit(loads)
    with pytest.raises(NotFittedError):
        clone(transformer).transform(loads)
    transformer.set_params(calendar="cyclic")
    with pytest.raises(ValueError):
        transformer.transform(loads)
    assert transformer.fit_transform(loads).shape == (6, 11)


def test_sklearn_pipeline(loads, december):
    pipeline = make_pipeline(
        FreightFeatureTransformer(
            nonlinear=True, geography=True, calendar="weekday", market="flagged"
        ),
        StandardScaler(),
        Ridge(alpha=1.0),
    )
    fitted = clone(pipeline).fit(loads, [800, 1200, 1800, 710, 1500, 1600])
    predicted = fitted.predict(december)
    assert predicted.shape == (31,)
    assert np.isfinite(predicted).all()
    assert len(fitted[:-1].get_feature_names_out()) == 27
    np.testing.assert_allclose(predicted[:-7], predicted[7:])
    with pytest.raises(NotFittedError):
        pipeline[0].transform(december)
