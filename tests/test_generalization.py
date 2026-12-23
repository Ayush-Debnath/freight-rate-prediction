"""FR-010 diagnostics on synthetic shipments, independent of generated artifacts."""

import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytestmark = pytest.mark.unit


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return tuple(
        importlib.import_module(name)
        for name in (
            "review_regularization",
            "learning_curves",
            "review_gaps",
            "review_complexity",
            "review_temporal_shift",
        )
    )


@pytest.fixture
def history():
    return pd.DataFrame(
        {
            "date": pd.date_range("2025-01-01", periods=4).repeat(17),
            "equipment": "Dry Van",
            "distance": 360.0,
            "posted_rate": 800.0,
        },
        index=np.arange(100, 168),
    )


def test_regularization_missing_combination(modules):
    reg = modules[0]
    rows = pd.DataFrame({"model": [f"{s}/{m}" for s in reg.SETS for m in reg.SETTINGS]})
    with pytest.raises(ValueError, match="33"):
        reg.losses(rows.iloc[:-1])


def test_regularization_duplicate(modules, monkeypatch):
    reg = modules[0]
    monkeypatch.setattr(reg, "SETS", ("F10",))
    monkeypatch.setattr(reg, "SETTINGS", ("OLS",))
    with pytest.raises(ValueError, match="duplicate"):
        reg.losses(pd.DataFrame({"model": "F10/OLS", "load_id": np.zeros(29222)}))


def test_nested_daily_samples(modules, history):
    curves = modules[1]
    runs = list(curves.subsets(history))
    assert len(runs) == 10
    for seed in ("42", "137", "2025"):
        previous = set()
        for pct, label, sample in runs:
            if label != seed:
                continue
            assert previous < set(sample.index) <= set(history.index)
            assert sample.index.is_unique and sample.index.is_monotonic_increasing
            assert sample.groupby("date").size().tolist() == [17 * pct // 100] * 4
            previous = set(sample.index)
    pd.testing.assert_frame_equal(runs[-1][2], history)
    for (_, _, a), (_, _, b) in zip(runs, curves.subsets(history), strict=True):
        pd.testing.assert_frame_equal(a, b)


def test_weighted_pool_and_missing_repeat(modules):
    curves = modules[1]
    rows = pd.DataFrame(
        {
            "model": "M",
            "pct": 50,
            "fold": np.repeat([1, 2, 3], 3),
            "train_n": 50,
            "eval_n": np.repeat([9855, 9696, 9671], 3),
            "seed": [42, 137, 2025] * 3,
            "train_mae": 0.0,
            "eval_mae": [0, 1, 2, 4, 5, 6, 90, 100, 110],
            "gap": [0, 1, 2, 4, 5, 6, 90, 100, 110],
        }
    )
    folds, pooled = curves.summarize(rows)
    assert folds.eval_mae.tolist() == [1, 5, 100]
    assert pooled.eval_mae.iloc[0] == pytest.approx((9855 + 9696 * 5 + 9671 * 100) / 29222)
    with pytest.raises(ValueError, match="coverage"):
        curves.summarize(rows.iloc[1:])


@pytest.mark.parametrize("n,k", [(1, 1), (99, 1), (100, 1), (101, 2), (201, 3)])
def test_tail_accounting(modules, n, k):
    errors = -np.arange(1, n + 1, dtype=float)
    result = modules[2].profile(errors)
    assert result["tail_n"] == k
    assert result["tail"] == pytest.approx(abs(errors[-k:]).sum() / n)
    assert result["rest"] + result["tail"] == pytest.approx(result["mae"])
    assert result["bias"] == pytest.approx(errors.mean())
    assert result["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))


@pytest.mark.parametrize("bad", [[], [np.nan], [np.inf], [[2, 3]]])
def test_invalid_errors(modules, bad):
    with pytest.raises(ValueError):
        modules[2].profile(bad)


@pytest.fixture
def benchmark():
    return pd.DataFrame(
        {
            "load_id": np.arange(29222),
            "date": np.repeat(["2025-03-01", "2025-05-01", "2025-07-01"], [9855, 9696, 9671]),
            "fold": np.repeat(["Fold 1", "Fold 2", "Fold 3"], [9855, 9696, 9671]),
            "posted_rate": 800.0,
            "predicted_rate": 801.0,
        }
    )


def test_matched_order(modules, benchmark):
    aligned = modules[3].aligned
    pd.testing.assert_frame_equal(aligned(benchmark), aligned(benchmark.iloc[::-1]))


@pytest.mark.parametrize(
    "field,value",
    [
        ("load_id", 1),
        ("date", "2025-09-01"),
        ("fold", "Fold 2"),
        ("posted_rate", 0),
        ("predicted_rate", np.inf),
    ],
)
def test_bad_benchmark(modules, benchmark, field, value):
    benchmark.loc[0, field] = value
    with pytest.raises(ValueError):
        modules[3].aligned(benchmark)


def test_same_day_isolation(modules, history):
    seen = []
    for fit, probe in modules[4].partitions(history):
        assert set(fit.index).isdisjoint(probe.index)
        assert set(fit.date) == set(probe.date) == set(history.date)
        assert len(fit) + len(probe) == len(history)
        seen.extend(probe.index)
    assert sorted(seen) == history.index.tolist()


def test_insufficient_day(modules, history):
    with pytest.raises(ValueError, match="four"):
        list(modules[4].partitions(history.iloc[:19]))


def test_mix_by_distance_and_equipment(modules):
    historical = pd.DataFrame({"distance": [249, 250, 250], "equipment": ["A", "A", "B"]})
    later = historical.iloc[[0, 1, 2, 2]]
    errors = pd.Series([-10, 20, -30], index=historical.index)
    assert modules[4].reweight(historical, later, errors.iloc[::-1]) == pytest.approx(22.5)


def test_new_cell_rejected(modules, history):
    with pytest.raises(ValueError, match="Unsupported"):
        modules[4].reweight(
            history, history.assign(distance=2000), pd.Series(1, index=history.index)
        )


@pytest.mark.parametrize("idx,method", [(2, "evaluate"), (4, "errors")])
def test_wrong_prediction_order(modules, history, idx, method, monkeypatch):
    class Reversed:
        def predict(self, x):
            return pd.Series(800, index=x.index[::-1])

    monkeypatch.setattr(modules[idx], "INPUTS", ["distance"])
    with pytest.raises(ValueError):
        getattr(modules[idx], method)(Reversed(), history)


def test_comparison_uses_mean_loss_and_fresh_models(modules, history, monkeypatch):
    shift = modules[4]
    fitted = []

    class Probe:
        def fit(self, x, y):
            assert x.columns.tolist() == ["distance"]
            assert x.index.equals(y.index) and set(x.index) <= set(history.index)
            fitted.append(self)
            self.price = 800 + (-10 if len(fitted) % 2 else 10)

        def predict(self, x):
            return np.full(len(x), self.price)

    monkeypatch.setattr(shift, "INPUTS", ["distance"])
    monkeypatch.setattr(shift, "build_candidate", lambda key: Probe())
    later = history.iloc[:8].assign(date=pd.Timestamp("2025-03-01"), posted_rate=805.0)
    later.index = later.index + 1000
    result = shift.compare(history, later, "synthetic")
    assert len(set(fitted)) == 4
    assert result["later_mae"] == pytest.approx(10)
    assert result["later_bias"] == pytest.approx(-5)
    assert result["fit_gap"] == pytest.approx(0)
    assert result["mix_part"] + result["within_part"] == pytest.approx(result["time_gap"])


@pytest.mark.parametrize("idx", [1, 4])
def test_holdout_boundary_precedes_fit(modules, monkeypatch, tmp_path, idx):
    from types import SimpleNamespace

    module = modules[idx]
    fold = SimpleNamespace(train_idx=[0], eval_idx=[1, 2], name="Fold 1")
    monkeypatch.setattr(module, "SIZES", ((1, 2),))
    monkeypatch.setattr(module, "build_split_plan", lambda *_: SimpleNamespace(folds=[fold]))
    monkeypatch.setattr(module, "build_candidate", lambda *_: pytest.fail("Unexpected fit"))
    data = pd.DataFrame({"load_id": [1, 2, 3], "date": ["2025-06-01", "2025-07-01", "2025-09-01"]})
    with pytest.raises(ValueError, match="Unsafe"):
        if idx == 1:
            module.measure(data, tmp_path, None)
        else:
            module.run(data, tmp_path)
