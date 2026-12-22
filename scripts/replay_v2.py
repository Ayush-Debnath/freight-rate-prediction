"""FR-009 exploratory replay. Uses labeled shipments only, no submission writes."""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.model_registry import build_candidate
from freight_rate.splits import build_split_plan

PERIODS = ["Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct"]
REFERENCES = {"EN": "F10/price/EN-0.001-0.95", "RPM_OLS": "F05/rpm/OLS"}
EXPECTED = [
    [98.9370, 113.3212, 101.3026, 139.2524],
    [134.1961, 173.6496, 109.8013, 106.8147],
]


def features(d, train, cities, market):
    """Assumes all same-day market inputs are available together at scoring."""
    x = pd.DataFrame(index=d.index)
    x["logd"] = np.log(d.distance)
    x["invd"] = 100 / d.distance
    x["dist"] = d.distance / 1000
    for e in ("Flatbed", "Reefer"):
        x[e] = (d.equipment == e).astype(float)
    median = train.weight[train.weight > 0].median()
    x["w"] = (d.weight.abs().fillna(median) - 32000) / 10000
    for side in ("pickup", "delivery"):
        for axis in ("lat", "lon"):
            key = f"{side}_{axis}"
            x[key] = d[key] / 10
    for k in range(1, 7):
        x[f"wd{k}"] = (d.date.dt.dayofweek == k).astype(float)
    if market:
        level = d.market_index.where(d.market_index > 0).groupby(d.date).transform("median")
        x["mkt"] = level - train.market_index.median()
    indicators = {
        f"{s}_{c}": (d[s] == c).astype(float) for s in ("pickup", "delivery") for c in cities
    }
    result = pd.concat([x, pd.DataFrame(indicators, index=d.index)], axis=1)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Invalid features or missing daily market median.")
    return result


def component(train, new, target, market):
    cities = sorted(set(train.pickup) | set(train.delivery))
    a = features(train, train, cities, market)
    b = features(new, train, cities, market)
    y = np.log(target / train.distance)
    weights = 0.5 ** ((train.date.max() - train.date).dt.days / (30 if market else 120))
    model = HuberRegressor(epsilon=1.35, alpha=1e-4, max_iter=5000)
    model.fit(a, y, sample_weight=weights)
    prediction = model.predict(b)
    if not market:
        from lightgbm import LGBMRegressor

        use = [c for c in a if not c.startswith(("pickup_", "delivery_"))]
        use += ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
        correction = LGBMRegressor(
            objective="huber",
            alpha=0.03,
            n_estimators=300,
            learning_rate=0.02,
            num_leaves=7,
            min_child_samples=200,
            reg_lambda=5,
            random_state=42,
            verbosity=-1,
            n_jobs=2,
        )
        correction.fit(a[use], y - model.predict(a), sample_weight=weights)
        prediction += correction.predict(b[use])
    return np.exp(prediction) * new.distance.to_numpy()


def scores(frame, names):
    error = frame[names].sub(frame.actual, axis=0)
    absolute = error.abs()
    return pd.DataFrame(
        {
            "n": len(frame),
            "mae": absolute.mean(),
            "rmse": np.sqrt(error.pow(2).mean()),
            "bias": error.mean(),
            "median_ae": absolute.median(),
            "within_10_pct": 100 * absolute.le(0.1 * frame.actual, axis=0).mean(),
            "top_1pct_mae_contribution": absolute.apply(
                lambda s: s.nlargest(int(np.ceil(len(s) * 0.01))).sum() / len(s)
            ),
        }
    )


def replay(dev, root, market_only=False):
    data = dev[["load_id", *INPUTS, "posted_rate"]].copy()
    data["date"] = pd.to_datetime(data.date)
    for col in set(data) - {"date", "load_id", "pickup", "delivery", "equipment"}:
        data[col] = data[col].astype(float)
    if len(data) != 48000 or not (data[["posted_rate", "distance"]] > 0).all().all():
        raise ValueError("Unexpected training data.")
    plan = build_split_plan(data[["load_id", "date"]], root / "configs/validation.yaml")
    data = data.set_index("load_id", verify_integrity=True)
    parts = {}
    for period, fold, n in zip(
        PERIODS, (*plan.folds, plan.holdout), [9855, 9696, 9671, 9523], strict=True
    ):
        train = data.iloc[fold.train_idx]
        test = data.iloc[fold.eval_idx]
        if len(test) != n or train.date.max() >= test.date.min():
            raise ValueError("Unexpected temporal split.")
        print(f"{period} | training {len(train):,} | evaluating {n:,}", flush=True)
        x, z, y = train[INPUTS], test[INPUTS], train.posted_rate
        out = pd.DataFrame(index=test.index)
        for name, key in REFERENCES.items():
            out[name] = np.asarray(build_candidate(key).fit(x, y).predict(z))
        out["B_market"] = component(x, z, y, True)
        if not market_only:
            out["A_no_market"] = component(x, z, y, False)
            out["V2"] = np.sqrt(out.A_no_market * out.B_market)
        if not np.isfinite(out.to_numpy()).all() or (out <= 0).any().any():
            raise ValueError("Invalid predictions.")
        names = list(out)
        parts[period] = out.assign(actual=test.posted_rate, date=test.date, period=period)
    combined = pd.concat(parts.values(), verify_integrity=True)
    groups = {
        **parts,
        "Mar-Aug pooled": combined[combined.date.dt.month <= 8],
        "Mar-Oct pooled": combined,
    }
    summary = pd.concat({k: scores(v, names) for k, v in groups.items()}, names=["period", "model"])
    table = summary.mae.unstack().loc[list(groups), names]
    np.testing.assert_allclose(table.loc[PERIODS, list(REFERENCES)].T, EXPECTED, atol=0.001, rtol=0)
    table.loc["Four-block mean"] = table.loc[PERIODS].mean()
    print(table.round(4).to_string())
    print(summary.loc["Mar-Oct pooled"].round(4).to_string())
    if not market_only:
        print("V2 minus reported rounded MAE (USD)")
        print((table.loc[PERIODS, "V2"] - [114, 142, 89, 103]).round(4).to_string())
    directory = root / "artifacts/metrics"
    directory.mkdir(parents=True, exist_ok=True)
    prefix = "fr009_market" if market_only else "fr009_replay"
    summary.to_csv(directory / f"{prefix}_metrics.csv")
    combined.to_csv(directory / f"{prefix}_predictions.csv")
    print("Verified both FR-008 references and 38,745 unique evaluation IDs.")
    print("Exploratory only. September-October has already been inspected.")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--market-only", action="store_true", help="Skip LightGBM and the blend.")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[1]
    with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("error", ConvergenceWarning)
        replay(load_datasets(load_config(project)).development, project, args.market_only)
