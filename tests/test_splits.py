"""Chronological split contracts on synthetic shipments."""

from pathlib import Path

import pandas as pd
import pytest
import yaml

from freight_rate.splits import build_split_plan

pytestmark = pytest.mark.unit
CONFIG = Path(__file__).resolve().parents[1] / "configs" / "validation.yaml"


@pytest.fixture
def loads():
    dates = pd.date_range("2025-01-01", "2025-10-31").repeat(2)
    return pd.DataFrame(
        {
            "load_id": [f"L{i}" for i in range(len(dates))],
            "date": dates.strftime("%Y-%m-%d"),
        }
    )


@pytest.mark.parametrize("shuffle", [False, True])
def test_exact_fold_membership(loads, shuffle):
    # Use a nonconsecutive index to distinguish positional indices from labels.
    loads.index = loads.index * 3 + 100
    if shuffle:
        loads = loads.sample(frac=1, random_state=42)
        loads["date"] = pd.to_datetime(loads["date"])
    plan = build_split_plan(loads, CONFIG)
    months = pd.to_datetime(loads["date"]).dt.month
    windows = [(3, 4), (5, 6), (7, 8), (9, 10)]
    evaluated = set()
    for split, (first, last) in zip((*plan.folds, plan.holdout), windows, strict=True):
        train = loads.iloc[split.train_idx]
        evaluation = loads.iloc[split.eval_idx]
        assert sorted(train.load_id) == sorted(loads.loc[months < first, "load_id"])
        assert sorted(evaluation.load_id) == sorted(
            loads.loc[months.between(first, last), "load_id"]
        )
        assert evaluated.isdisjoint(evaluation.load_id)
        evaluated.update(evaluation.load_id)


@pytest.mark.parametrize("column", ["load_id", "date"])
def test_required_columns(loads, column):
    with pytest.raises(ValueError, match="Missing required"):
        build_split_plan(loads.drop(columns=column), CONFIG)


@pytest.mark.parametrize("bad_id", [None, "  ", "L1", " L1 "])
def test_bad_identifier(loads, bad_id):
    loads.loc[0, "load_id"] = bad_id
    with pytest.raises(ValueError, match="complete and unique"):
        build_split_plan(loads, CONFIG)


@pytest.mark.parametrize("value", ["2025-02-30", None, "2025-11-01", "2024-12-31"])
def test_invalid_date(loads, value):
    loads.loc[0, "date"] = value
    with pytest.raises(ValueError):
        build_split_plan(loads, CONFIG)


def test_missing_day(loads):
    with pytest.raises(ValueError, match="calendar coverage"):
        build_split_plan(loads[loads.date != "2025-05-01"], CONFIG)


@pytest.mark.parametrize(
    "settings",
    [
        None,
        {},
        {"fold_starts": []},
        {"fold_starts": "2025-03-01"},
        {"fold_starts": [3]},
        {"fold_starts": ["2025-03-15"]},
        {"fold_starts": ["2025-01-01"]},  # empty training
        {"fold_starts": ["2025-03-01", "2025-04-01"]},  # overlapping
        {"fold_starts": ["2025-05-01", "2025-03-01"]},  # reversed
        {"fold_starts": ["2025-08-01"]},  # crosses into September
        {"fold_starts": ["2025-09-01"]},
    ],
)
def test_invalid_plan(loads, tmp_path, settings):
    path = tmp_path / "validation.yaml"
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        build_split_plan(loads, path)


def test_custom_schedule_uses_config(loads, tmp_path):
    path = tmp_path / "validation.yaml"
    path.write_text('fold_starts: ["2025-04-01"]', encoding="utf-8")
    plan = build_split_plan(loads, path)
    assert len(plan.folds) == 1
    assert loads.iloc[plan.folds[0].eval_idx].date.min() == "2025-04-01"
    assert loads.iloc[plan.holdout.eval_idx].date.min() == "2025-09-01"
