"""Exercise the final pipelines, file contracts and audit with synthetic data."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from freight_rate.model_registry import build_candidate

pytestmark = pytest.mark.unit


@pytest.fixture(scope="module")
def api():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield SimpleNamespace(
            val=importlib.import_module("predict_validation"),
            dec=importlib.import_module("predict_december"),
            store=importlib.import_module("save_final_models"),
            audit=importlib.import_module("audit_predictions"),
            drift=importlib.import_module("audit_validation_drift"),
            fit=importlib.import_module("refit_final"),
        )


@pytest.fixture(scope="module")
def fitted(api):
    rng = np.random.default_rng(123)
    n = 180
    miles = rng.uniform(180, 1700, n)
    x = pd.DataFrame(
        {
            "distance": miles,
            "date": pd.date_range("2025-01-01", periods=n),
            "weight": rng.uniform(10000, 42000, n),
            "market_index": rng.uniform(0.8, 1.2, n),
            "equipment": rng.choice(["Dry Van", "Reefer", "Flatbed"], n),
        }
    )
    for side, city in [("pickup", "Lexington"), ("delivery", "Fort Wayne")]:
        x[side] = [city] + [f"{side}-{i}" for i in range(1, n)]
        x[f"{side}_lat"] = rng.uniform(30, 45, n)
        x[f"{side}_lon"] = rng.uniform(-115, -80, n)
    y = pd.Series(200 + 2 * miles + 100 * (x.market_index - 1))
    with threadpool_limits(limits=1):
        models = {k: build_candidate(v).fit(x, y) for k, v in api.store.EXPECTED.items()}
    return x, y, models


@pytest.fixture
def validation(fitted):
    x, _, _ = fitted
    frame = x.iloc[np.arange(12000) % len(x)].reset_index(drop=True)
    frame["load_id"] = [f"TE-{i:06d}" for i in range(1, 12001)]
    frame["date"] = pd.date_range("2025-11-01", "2025-12-31").take(np.arange(12000) % 61)
    template = frame[["load_id"]].assign(predicted_rate=np.nan)
    return frame, template


@pytest.fixture
def december():
    return pd.DataFrame(
        {
            "pickup": "Lexington",
            "delivery": "Fort Wayne",
            "distance": 360,
            "equipment": "Dry Van",
            "weight": 32000,
            "date": pd.date_range("2025-12-01", periods=31),
            "predicted_rate": np.nan,
        }
    )


def test_template_alignment_and_excluded_quote(api, validation, tmp_path):
    frame, template = validation

    class Probe:
        fitted_candidate_ = api.store.EXPECTED["validation"]

        def predict(self, x):
            assert {"quote_signal", "load_id", "posted_rate", "predicted_rate"}.isdisjoint(
                x.columns
            )
            return x.distance.to_numpy() + 0.001

    frame["distance"] = np.arange(12000) + 100.0
    frame["quote_signal"] = 999.0
    out = api.val.predict(Probe(), frame.sample(frac=1, random_state=8), template)
    assert out.load_id.tolist() == template.load_id.tolist()
    np.testing.assert_array_equal(out.predicted_rate, frame.distance)
    assert template.predicted_rate.isna().all()
    path = tmp_path / "validation.csv"
    api.val.export(path, out)
    api.val.verify(path, out)
    with pytest.raises(FileExistsError):
        api.val.export(path, out)
    out.iloc[::-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match="order"):
        api.val.verify(path, out)


@pytest.mark.parametrize(
    "change", ["missing", "duplicate", "unknown", "target", "calendar", "filled", "columns"]
)
def test_validation_rejects_invalid_inputs(api, validation, change):
    frame, template = validation
    if change == "missing":
        frame = frame.iloc[1:]
    elif change == "duplicate":
        frame.loc[0, "load_id"] = frame.loc[1, "load_id"]
    elif change == "unknown":
        template.loc[0, "load_id"] = "unknown"
    elif change == "target":
        frame["posted_rate"] = 1
    elif change == "calendar":
        frame["date"] = pd.Timestamp("2025-10-01")
    elif change == "filled":
        template.loc[0, "predicted_rate"] = 1
    else:
        template = template.iloc[:, ::-1]
    with pytest.raises(ValueError):
        api.val.predict(None, frame, template)


@pytest.mark.parametrize("bad", [0.0, -1.0, 0.001, np.nan, np.inf])
def test_price_rejection(api, validation, bad):
    probe = SimpleNamespace(
        fitted_candidate_=api.store.EXPECTED["validation"], predict=lambda x: np.full(len(x), bad)
    )
    with pytest.raises(ValueError, match="Invalid USD"):
        api.val.predict(probe, *validation)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("distance", 359),
        ("weight", 32001),
        ("equipment", "Reefer"),
        ("pickup", "Other"),
        ("delivery", "Other"),
        ("date", pd.Timestamp("2025-12-02")),
        ("predicted_rate", 1.0),
    ],
)
def test_december_rejects_modified_scenario(api, december, field, value):
    december.loc[0, field] = value
    with pytest.raises(ValueError):
        api.dec.predict(None, december)


def test_december_prices_are_total_dollars(api, fitted, december, tmp_path):
    model = fitted[2]["december"]
    result = api.dec.predict(model, december)
    assert december.predicted_rate.isna().all()
    assert result.groupby(december.date.dt.weekday).predicted_rate.nunique().eq(1).all()
    rpm = model.pipeline_.predict(december.drop(columns="predicted_rate"))
    np.testing.assert_allclose(result.predicted_rate, 360 * rpm, rtol=0, atol=0.005001)
    path = tmp_path / "december.csv"
    api.dec.export(path, result)
    api.dec.verify(path, result)
    with pytest.raises(FileExistsError):
        api.dec.export(path, result)
    result.loc[0, "predicted_rate"] += 0.01
    with pytest.raises(AssertionError):
        api.dec.verify(path, result)


def test_saved_pipelines(api, fitted, tmp_path):
    x, y, models = fitted
    dest = tmp_path / "models"
    report = api.store.save(dest, models, x, y)
    assert set(report.track) == {"december", "validation"}
    assert report.max_delta_usd.le(1e-7).all()
    with pytest.raises(ValueError, match="Development"):
        api.store.compare(dest, models, x, y + 1)
    with pytest.raises(FileExistsError):
        api.store.save(dest, models, x, y)
    assert set(api.store.load_models(dest)) == set(models)


@pytest.mark.parametrize("issue", ["version", "checksum", "assignment"])
def test_damage_detected_before_deserialization(api, fitted, tmp_path, monkeypatch, issue):
    x, y, models = fitted
    dest = tmp_path / "bundle"
    api.store.save(dest, models, x, y)
    path = dest / "manifest.json"
    info = json.loads(path.read_text(encoding="utf-8"))
    if issue == "version":
        info["versions"]["python"] = "0.0"
    elif issue == "checksum":
        (dest / "december.joblib").write_bytes(b"corrupt")
    else:
        info["assignments"]["validation"] = "unknown"
    path.write_text(json.dumps(info), encoding="utf-8")
    monkeypatch.setattr(api.store.joblib, "load", lambda *_: pytest.fail("Premature load"))
    with pytest.raises(ValueError, match="Checksum|Incompatible"):
        api.store.load_models(dest)


def test_market_sensitivity_and_coverage(api, fitted):
    x, _, models = fitted
    frame = x.copy()
    frame.loc[0, "market_index"] = np.nan
    frame.loc[1, "pickup"] = "New City"
    frame["predicted_rate"] = models["validation"].predict(frame).round(2)
    table = api.audit.summarize(x, frame, models["validation"])
    assert table.groupby("dimension").n.sum().eq(len(x)).all()
    assert table.loc[table.group.eq("Missing"), "mean_effect_usd"].item() == pytest.approx(0.0)
    assert api.drift.coverage(x, frame)["new_city_rows"] == 1


def test_invalid_weights_excluded_from_drift(api):
    values = pd.DataFrame({"weight": [100.0, 200.0, 300.0]})
    result = api.drift.compare(
        values, pd.DataFrame({"weight": [np.nan, -1.0, 0.0, 200.0, 400.0]}), "weight"
    )
    assert (result["valid"], result["nonpositive"], result["missing"]) == (2, 2, 1)
    assert result["outside_range_n"] == 1
    assert result["median"] == 300


def test_refit_rejects_partial_history(api, fitted):
    with pytest.raises(ValueError, match="48,000"):
        api.fit.training_data(fitted[0])
