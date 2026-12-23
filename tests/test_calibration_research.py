"""Synthetic FR-011 checks independent of generated forecasts and shipment files."""

from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))


def test_tail_contributions():
    result = import_module("review_calibration_bias").profile([-100, 5, 5, 5])
    assert result["tail_n"] == 1
    assert result["tail_mae"] == 25
    assert result["tail_bias"] == -25
    assert result["rest_bias"] == 3.75
    assert result["bias"] == -21.25
    assert result["median_error"] == 5
    assert result["under_pct"] == 25


@pytest.mark.parametrize("errors", [[], [np.nan], [np.inf], [[1, 2]]])
def test_bad_residuals(errors):
    with pytest.raises(ValueError):
        import_module("review_calibration_bias").profile(errors)


@pytest.fixture
def pair():
    history = pd.DataFrame(
        {"date": [pd.Timestamp("2025-04-30")], "actual": [110], "EN": [100], "LPD": [55]}
    )
    future = pd.DataFrame(
        {"date": [pd.Timestamp("2025-05-01")], "EN": [200], "LPD": [100]}, index=[1]
    )
    return history, future


def test_previous_errors_only(pair):
    prices, _ = import_module("evaluate_calibration").correct(*pair)
    np.testing.assert_allclose(
        prices.loc[1, ["EN_add", "EN_scale", "LPD_add", "LPD_scale"]], [210, 220, 155, 200]
    )


@pytest.mark.parametrize("problem", ["target", "time", "overlap", "negative"])
def test_bad_future(pair, problem):
    history, future = pair
    if problem == "target":
        future["actual"] = 100
    elif problem == "time":
        future["date"] = history.date.iloc[0]
    elif problem == "overlap":
        future.index = history.index
    else:
        history["actual"] = 1
        future["EN"] = 2
    with pytest.raises(ValueError):
        import_module("evaluate_calibration").correct(history, future)


def test_geometric_weights():
    prices = pd.DataFrame({"EN": [100], "LPD": [1600]}, index=["shipment"])
    output = import_module("evaluate_blends").blend(prices)
    np.testing.assert_allclose(output.loc["shipment", ["EN_LPD25", "EN_LPD50"]], [200, 400])


@pytest.mark.parametrize("price", [0, -1, np.nan, np.inf])
def test_bad_base_prices(price):
    with pytest.raises(ValueError):
        import_module("evaluate_blends").blend(pd.DataFrame({"EN": [price], "LPD": [100]}))


def test_duplicate_blend_rows():
    prices = pd.DataFrame({"EN": [100, 200], "LPD": [1600, 200]}, index=[1, 1])
    with pytest.raises(ValueError):
        import_module("evaluate_blends").blend(prices)


@pytest.fixture
def features():
    return pd.DataFrame({f"x{i}": [0, 0, 0] for i in range(16)}).assign(
        distance=[500, 1500, 1800], market_miles=[12, -10, 20], Flatbed=[0, 1, 0], Reefer=[0, 0, 1]
    )


def test_knots(features):
    out = import_module("evaluate_distance").hinges(features)
    assert out.above_500.tolist() == [0, 1000, 1300]
    assert out.above_1500.tolist() == [0, 0, 300]


def test_market_removal(features):
    out = import_module("evaluate_market_removal").remove_market(features)
    pd.testing.assert_frame_equal(out, features.drop(columns="market_miles"))


def test_huber_design(features):
    expected = features.copy()
    pd.testing.assert_frame_equal(
        import_module("evaluate_price_huber").unchanged(features), expected
    )


def test_equipment_slopes(features):
    out = import_module("evaluate_market_interactions").market_interactions(features)
    assert out.Flatbed_market_miles.tolist() == [0, -10, 0]
    assert out.Reefer_market_miles.tolist() == [0, 0, 20]


def test_conflicting_flags(features):
    features.loc[1, "Reefer"] = 1
    with pytest.raises(ValueError):
        import_module("evaluate_market_interactions").market_interactions(features)


@pytest.fixture
def rows():
    audit = import_module("audit_challengers")
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime([f"2025-{i:02d}-01" for i in range(5, 9)]),
            "period": ["May-Jun"] * 2 + ["Jul-Aug"] * 2,
            "actual": 100,
            "EN": 112,
            "LPD": 110,
        }
    )
    for group in audit.FILES.values():
        for name in group:
            frame[name] = 108
    return frame


@pytest.mark.parametrize(
    ("prices", "passes"),
    [
        ([108] * 4, True),
        ([108.0001] * 4, False),
        ([107, 107, 107, 110], True),
        ([104, 111, 104, 111], False),
        ([100, 100, 109, 112], False),
        ([100, 100, 100, 120], True),
    ],
)
def test_independent_screen_agrees(rows, prices, passes):
    rows["EN_LPD50"] = prices
    ref, table, _, _ = import_module("audit_challengers").screen(rows)
    other, _, checks = import_module("evaluate_calibration").assess(rows)
    assert ref == other == "LPD"
    assert len(table) == 10
    assert bool(table.at["EN_LPD50", "metric_pass"]) is passes
    pd.testing.assert_series_equal(table.metric_pass.sort_index(), checks.metric_pass.sort_index())


def test_reference_tie(rows):
    rows["EN"] = 110
    assert import_module("audit_challengers").screen(rows)[0] == "EN"


def test_absolute_bias_veto(rows):
    rows["LPD"] = [90, 110, 90, 110]
    result = import_module("audit_challengers").screen(rows)[1]
    assert result.gain_ok.all()
    assert not result.bias_ok.any()
    assert not result.metric_pass.any()


def test_rmse_veto(rows):
    rows["LPD"] = [108, 108, 112, 112]
    rows["EN_LPD50"] = [100, 100, 100, 122]
    result = import_module("audit_challengers").screen(rows)[1].loc["EN_LPD50"]
    assert result.blocks_ok == 2 and result.months_won == 3 and result.gain_ok and result.bias_ok
    assert not result.rmse_ok and not result.metric_pass


def test_fixed_reference_omissions(rows):
    rows["EN"] = [100, 100, 100, 150]
    rows["EN_LPD50"] = [104, 111, 104, 111]
    ref, table, monthly, omitted = import_module("audit_challengers").screen(rows)
    assert ref == "LPD"
    np.testing.assert_allclose(monthly.loc["EN_LPD50"], [6, -1, 6, -1])
    np.testing.assert_allclose(omitted.loc["EN_LPD50"], [4 / 3, 11 / 3, 4 / 3, 11 / 3])
    assert not table.at["EN_LPD50", "metric_pass"]


def test_missing_month(rows):
    with pytest.raises(ValueError, match="four evaluation months"):
        import_module("audit_challengers").screen(rows.iloc[:-1])


@pytest.mark.parametrize("column", ["EN_add", "LPD_scale", "EN_LPD25", "EN_LPD50"])
def test_formula_corruption(rows, column):
    verify = import_module("audit_challengers").verify_formulas
    previous = rows.iloc[:1].assign(period="Mar-Apr", date=pd.Timestamp("2025-04-30"))
    original = pd.concat([previous, rows], ignore_index=True)
    for base in ["EN", "LPD"]:
        rows[base + "_add"] = 100.0
        rows[base + "_scale"] = 100.0
    rows["EN_LPD25"] = 112**0.75 * 110**0.25
    rows["EN_LPD50"] = np.sqrt(112 * 110)
    verify(original, rows)
    rows.loc[0, column] += 0.01
    with pytest.raises(AssertionError):
        verify(original, rows)
