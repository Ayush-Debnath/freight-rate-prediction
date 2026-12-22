"""Explore a trailing weekly market level and daily departures on FR-009 folds."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from replay_v2 import PERIODS, features, scores
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.splits import build_split_plan


def market_parts(frame):
    """Same-day batches required. Warm up using available days in the first week."""
    positive = frame.market_index.where(frame.market_index > 0)
    daily = positive.groupby(frame.date).median().sort_index()
    if daily.isna().any() or not daily.index.equals(
        pd.date_range(daily.index.min(), daily.index.max())
    ):
        raise ValueError("Need one or more positive observations every day.")
    level = daily.rolling(7, min_periods=1).mean()
    return pd.DataFrame({"level": level, "departure": daily - level})


def fit_fold(train, test, target):
    cities = sorted(set(train.pickup) | set(train.delivery))
    batch = pd.concat([train, test], verify_integrity=True)
    parts = market_parts(batch)
    pd.testing.assert_frame_equal(parts.loc[: train.date.max()], market_parts(train))
    # A change on the last scoring day cannot affect any previous day.
    altered = batch.copy()
    altered.loc[altered.date == test.date.max(), "market_index"] = 10.0
    pd.testing.assert_frame_equal(parts.iloc[:-1], market_parts(altered).iloc[:-1])
    x = features(batch, train, cities, False)
    x["departure"] = batch.date.map(parts.departure)
    y = np.log(target / train.distance)
    weights = 0.5 ** ((train.date.max() - train.date).dt.days / 30)
    result = pd.DataFrame(index=test.index)
    for name in ("departure_only", "level_plus_departure"):
        if name == "level_plus_departure":
            x["level"] = batch.date.map(parts.level) - train.market_index.median()
        model = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=5000)
        model.fit(x.loc[train.index], y, sample_weight=weights)
        result[name] = np.exp(model.predict(x.loc[test.index])) * test.distance.to_numpy()
    if not np.isfinite(result.to_numpy()).all() or (result <= 0).any().any():
        raise ValueError("Invalid predicted prices.")
    return result


def run(dev, root):
    folder = root / "artifacts" / "metrics"
    saved = pd.read_csv(
        folder / "fr009_replay_predictions.csv",
        usecols=["load_id", "actual", "period", "date", "B_market"],
        parse_dates=["date"],
    ).set_index("load_id", verify_integrity=True)
    expected = pd.read_csv(folder / "fr009_replay_metrics.csv").set_index(
        ["period", "model"], verify_integrity=True
    )
    d = dev[["load_id", *INPUTS, "posted_rate"]].copy()
    d["date"] = pd.to_datetime(d.date)
    for col in set(d) - {"date", "load_id", "pickup", "delivery", "equipment"}:
        d[col] = d[col].astype(float)
    if len(d) != 48000 or not (d[["posted_rate", "distance"]] > 0).all().all():
        raise ValueError("Unexpected development inputs.")
    plan = build_split_plan(d[["load_id", "date"]], root / "configs/validation.yaml")
    d = d.set_index("load_id", verify_integrity=True)
    blocks = {}
    for period, split, n in zip(
        PERIODS, (*plan.folds, plan.holdout), [9855, 9696, 9671, 9523], strict=True
    ):
        train = d.iloc[split.train_idx]
        test = d.iloc[split.eval_idx]
        ref = saved.loc[test.index]
        if len(test) != n or train.date.max() >= test.date.min() or not ref.period.eq(period).all():
            raise ValueError("Unexpected temporal split.")
        np.testing.assert_array_equal(ref.date.to_numpy(), test.date.to_numpy())
        np.testing.assert_allclose(ref.actual, test.posted_rate, rtol=0, atol=1e-8)
        if not np.isfinite(ref.B_market).all() or (ref.B_market <= 0).any():
            raise ValueError("Invalid baseline.")
        np.testing.assert_allclose(
            (ref.B_market - ref.actual).abs().mean(),
            expected.loc[(period, "B_market"), "mae"],
            rtol=0,
            atol=1e-7,
        )
        print(f"{period} | training {len(train):,} | scoring {n:,}", flush=True)
        new = fit_fold(train[INPUTS], test[INPUTS], train.posted_rate)
        blocks[period] = ref.join(new, validate="one_to_one")
    full = pd.concat(blocks.values(), verify_integrity=True)
    if len(full) != len(saved) or len(full) != 38745:
        raise ValueError("Unexpected evaluation coverage.")
    names = ["B_market", "departure_only", "level_plus_departure"]
    groups = {
        **blocks,
        "Mar-Aug": full[full.date.dt.month <= 8],
        "May-Oct": full[full.date.dt.month >= 5],
        "Mar-Oct": full,
    }
    summary = pd.concat({k: scores(v, names) for k, v in groups.items()}, names=["period", "model"])
    mae = summary.mae.unstack().loc[list(groups), names]
    monthly = (
        full[names].sub(full.actual, axis=0).abs().groupby(full.date.dt.strftime("%Y-%m")).mean()
    )
    print("MAE in USD per shipment. Same-day market inputs required.")
    print(mae.round(4).to_string())
    print(summary.loc["Mar-Oct"].round(4).to_string())
    print("Exploratory only. All 38,745 loads retained.")
    summary.to_csv(folder / "fr009_components_metrics.csv")
    monthly.to_csv(folder / "fr009_components_monthly.csv", index_label="month")
    full.to_csv(folder / "fr009_components_predictions.csv")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("error", ConvergenceWarning)
        run(load_datasets(load_config(project)).development, project)
