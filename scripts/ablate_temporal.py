"""Exploratory paired changes to the weighted log-RPM Huber models."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from compare_replay import MODELS, validate
from replay_v2 import INPUTS, PERIODS, build_split_plan, features, scores
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from threadpoolctl import threadpool_limits

# B_market already gives daily market with a 30-day half-life.
VARIANTS = {
    "none120": (False, 120),
    "none30": (False, 30),
    "daily120": (True, 120),
    "daily_equal": (True, None),
}
CONTRASTS = {
    "Add daily market at 120d": ("none120", "daily120"),
    "Add daily market at 30d": ("none30", "B_market"),
    "120d to 30d without market": ("none120", "none30"),
    "120d to 30d with market": ("daily120", "B_market"),
    "Equal to 30d with market": ("daily_equal", "B_market"),
    "Add LightGBM without market at 120d": ("none120", "A_no_market"),
}


def fit_controls(train, test, target, period):
    cities = sorted(set(train.pickup) | set(train.delivery))
    y = np.log(target / train.distance)
    age = (train.date.max() - train.date).dt.days
    out = pd.DataFrame(index=test.index)
    for market in (False, True):
        x = features(train, train, cities, market)
        z = features(test, train, cities, market)
        for name, (use_market, days) in VARIANTS.items():
            if market != use_market:
                continue
            print(f"{period} | {name}", flush=True)
            weights = None if days is None else 0.5 ** (age / days)
            model = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=5000)
            model.fit(x, y, sample_weight=weights)
            out[name] = np.exp(model.predict(z)) * test.distance.to_numpy()
    if not np.isfinite(out.to_numpy()).all() or (out <= 0).any().any():
        raise ValueError("Invalid predictions.")
    return out


def summarize(frame):
    names = [*MODELS, *VARIANTS]
    groups = {p: frame[frame.period == p] for p in PERIODS}
    groups["Mar-Aug"] = frame[frame.date.dt.month <= 8]
    groups["Mar-Oct"] = frame
    metrics = pd.concat(
        {key: scores(part, names) for key, part in groups.items()},
        names=["period", "model"],
    )
    mae = metrics.mae.unstack().loc[list(groups), names]
    gains = pd.DataFrame({key: mae[old] - mae[new] for key, (old, new) in CONTRASTS.items()}).T
    errors = frame[names].sub(frame.actual, axis=0).abs()
    monthly = errors.groupby(frame.date.dt.strftime("%Y-%m")).mean()
    return metrics, mae, gains, monthly


def run(dev, root):
    folder = root / "artifacts" / "metrics"
    saved = pd.read_csv(folder / "fr009_replay_predictions.csv", parse_dates=["date"])
    validate(saved, pd.read_csv(folder / "fr009_replay_metrics.csv"))
    saved = saved.set_index("load_id", verify_integrity=True)
    d = dev[["load_id", *INPUTS, "posted_rate"]].copy()
    d["date"] = pd.to_datetime(d.date)
    for col in set(d) - {"date", "load_id", "pickup", "delivery", "equipment"}:
        d[col] = d[col].astype(float)
    if len(d) != 48000 or not (d[["posted_rate", "distance"]] > 0).all().all():
        raise ValueError("Invalid development data.")
    plan = build_split_plan(d[["load_id", "date"]], root / "configs/validation.yaml")
    d = d.set_index("load_id", verify_integrity=True)
    parts = []
    for period, split in zip(PERIODS, (*plan.folds, plan.holdout), strict=True):
        t = d.iloc[split.train_idx]
        v = d.iloc[split.eval_idx]
        ref = saved.loc[v.index]
        if t.date.max() >= v.date.min() or not ref.period.eq(period).all():
            raise ValueError("Split mismatch.")
        np.testing.assert_array_equal(ref.date.to_numpy(), v.date.to_numpy())
        np.testing.assert_allclose(ref.actual, v.posted_rate, rtol=0, atol=1e-8)
        controls = fit_controls(t[INPUTS], v[INPUTS], t.posted_rate, period)
        parts.append(ref.join(controls, validate="one_to_one"))
    frame = pd.concat(parts, verify_integrity=True)
    if len(frame) != len(saved):
        raise ValueError("Incomplete evaluation coverage.")
    metrics, mae, gains, monthly = summarize(frame)
    print("MAE in USD per shipment")
    print(mae.T.round(4).to_string())
    print("Positive gain means the stated change lowered MAE in USD.")
    print(gains.round(4).to_string())
    print("Exploratory only. All rows retained. September-October previously seen.")
    metrics.to_csv(folder / "fr009_controls_metrics.csv")
    gains.to_csv(folder / "fr009_controls_gains.csv", index_label="change")
    monthly.to_csv(folder / "fr009_controls_monthly.csv", index_label="month")
    frame.to_csv(folder / "fr009_controls_predictions.csv")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("error", ConvergenceWarning)
        run(load_datasets(load_config(project)).development, project)
