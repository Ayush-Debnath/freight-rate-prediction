"""FR-007 contracts using synthetic shipments and no saved benchmark outputs."""

import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return SimpleNamespace(
        ev=importlib.import_module("evaluate_holdout"),
        diag=importlib.import_module("diagnose_holdout"),
        dec=importlib.import_module("diagnose_december"),
        selection=importlib.import_module("check_selection"),
    )


@pytest.fixture
def protocol():
    return yaml.safe_load((ROOT / "configs/model_selection.yaml").read_text(encoding="utf-8"))


@pytest.fixture
def shortlist(protocol):
    rows = []
    for track in protocol["tracks"].values():
        for rank, name in enumerate([track["primary"], *track["comparisons"]], start=1):
            rows.append(
                {
                    "model": name,
                    "market": track["market"],
                    "mae": rank,
                    "worst_mae": rank,
                    "n": 29222,
                    "nonpositive_predictions": 0,
                    **{f"Fold {i}": rank for i in range(1, 4)},
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.parametrize("field", ["policy", "rows", "start", "train_end"])
def test_holdout_contract(modules, protocol, shortlist, field):
    protocol["holdout"][field] = None
    with pytest.raises(ValueError, match="holdout"):
        modules.selection.check_selection(protocol, shortlist)


@pytest.mark.parametrize("track", ["validation", "december"])
def test_reject_reassignment(modules, protocol, shortlist, track):
    spec = protocol["tracks"][track]
    spec["primary"], spec["comparisons"][0] = spec["comparisons"][0], spec["primary"]
    with pytest.raises(ValueError, match="Primary"):
        modules.selection.check_selection(protocol, shortlist)


@pytest.mark.parametrize("column", ["mae", "worst_mae", "Fold 1", "n", "nonpositive_predictions"])
def test_inconsistent_shortlist(modules, protocol, shortlist, column):
    shortlist.loc[0, column] += 1
    with pytest.raises((ValueError, AssertionError)):
        modules.selection.check_selection(protocol, shortlist)


def test_error_metrics(modules):
    y = pd.Series([100.0, 200.0, 300.0, 400.0])
    result = modules.ev.scores(y, pd.Series([105.0, 180.0, 360.0, 300.0]))
    assert result["mean_bias"] == pytest.approx(-13.75)
    assert result["mae"] == pytest.approx(46.25)
    assert result["within_5_pct"] == 25
    assert result["within_20_pct"] == 75
    assert result["p90_ae"] == pytest.approx(88)
    assert result["p99_ae"] == pytest.approx(98.8)


def test_evaluation_isolation(modules, monkeypatch, tmp_path, shortlist, protocol):
    ev = modules.ev
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs/model_selection.yaml").write_text(
        yaml.safe_dump(protocol), encoding="utf-8"
    )
    metrics = tmp_path / "artifacts/metrics"
    metrics.mkdir(parents=True)
    shortlist.to_csv(metrics / "fr006_shortlist.csv", index=False)

    def frame(prefix, n, dates):
        idx = pd.Index([f"{prefix}{i}" for i in range(n)], name="load_id")
        df = pd.DataFrame(1.0, columns=ev.INPUTS, index=idx)
        df["date"] = pd.to_datetime(np.resize(dates, n))
        df["posted_rate"] = 100.0 + np.arange(n) % 3
        return df

    train = frame("a", 6, ["2025-08-30", "2025-08-31"])
    test = frame("b", 9523, ["2025-09-01", "2025-10-01"])
    monkeypatch.setattr(ev, "split_data", lambda *_: (train, test))
    seen = []

    class Probe:
        def __init__(self, name):
            self.name = name

        def fit(self, x, y):
            assert x.index.equals(train.index)
            pd.testing.assert_series_equal(y, train.posted_rate)
            assert {"posted_rate", "quote_signal", "load_id"}.isdisjoint(x.columns)
            return self

        def predict(self, x):
            assert {"posted_rate", "quote_signal", "load_id"}.isdisjoint(x.columns)
            if x.index.equals(test.index):
                assert ("market_index" in x.columns) == (
                    self.name in modules.selection.TRACKS["validation"]
                )
                seen.append(self.name)
            return np.full(len(x), 100.0)

    monkeypatch.setattr(ev, "build_candidate", Probe)
    summary, monthly, details = ev.evaluate(None, tmp_path)
    assert len(seen) == 6 and set(seen) == set(ev.CANDIDATES)
    assert set(summary.loc[summary.role.eq("primary"), "model"]) == {
        modules.diag.EN,
        modules.diag.RPM,
    }
    assert len(monthly) == 12 and monthly.groupby("model").n.sum().eq(9523).all()
    assert details.groupby("model").load_id.nunique().eq(9523).all()
    np.testing.assert_allclose(details.error, details.predicted_rate - details.posted_rate)
    np.testing.assert_allclose(details.absolute_error, details.error.abs())


@pytest.fixture
def loads():
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-09-28", periods=6),
            "pickup": ["Lexington"] * 5 + ["Fort Wayne"],
            "delivery": ["Fort Wayne"] * 5 + ["Lexington"],
            "distance": [324, 396, 397, 360, 360, 360],
            "weight": [28800, 35200, 32000, np.nan, 32000, 32000],
            "equipment": ["Dry Van"] * 4 + ["Reefer", "Dry Van"],
            "posted_rate": [100.0] * 6,
            "F05/rpm/OLS": [90.0, 120.0, 110.0, 100.0, 115.0, 100.0],
        }
    )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Comparable", [0, 1, 5]),
        ("Lane Dry Van", [0, 1, 2, 3]),
        ("Lane comparable", [0, 1]),
        ("September peers", [0, 1]),
        ("October peers", [5]),
    ],
)
def test_peer_membership(modules, loads, name, expected):
    assert modules.dec.groups(loads)[name].index.tolist() == expected


def test_zero_support_is_undefined(modules, loads):
    result = modules.dec.score(loads.iloc[:0], modules.dec.RPM)
    assert result["n"] == 0
    assert all(pd.isna(result[k]) for k in ("mae", "bias", "median_ae", "within_10_pct"))


def test_peer_error_direction(modules, loads):
    result = modules.dec.score(loads.iloc[:2], modules.dec.RPM)
    assert result["bias"] == 5 and result["mae"] == 15
    assert result["within_10_pct"] == 50


def test_segment_accounting(modules, loads):
    loads["rpm"] = 2.0
    loads["market_index"] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    test = loads.copy()
    test.loc[0, "market_index"] = np.nan
    test.loc[1, "rpm"] = 5.0
    test[modules.diag.EN] = 120.0
    out = modules.diag.segments(loads, test)
    assert out.groupby("dimension").n.sum().eq(6).all()
    np.testing.assert_allclose(out.groupby("dimension").gap_contribution.sum(), 20 - 55 / 6)
    assert out.loc[out.segment.eq("Outside factor two"), "n"].item() == 1
    assert out.loc[out.segment.eq("Missing"), "n"].tolist() == [1, 1]
