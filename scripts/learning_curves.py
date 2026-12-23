"""Measure sample-size sensitivity at fixed development cutoffs, in USD per shipment."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.metrics import regression_metrics
from freight_rate.model_registry import build_candidate
from freight_rate.splits import build_split_plan

MODELS = ("F10/price/EN-0.001-0.95", "F05/rpm/OLS")
SEEDS = (42, 137, 2025)
SIZES = ((9255, 9855), (19110, 9696), (28806, 9671))


def subsets(train):
    """Nested prefixes within each date. Return rows in original training order."""
    days = train.groupby("date", sort=True).indices
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        ranks = [rng.permutation(group) for group in days.values()]
        for pct in (25, 50, 75):
            positions = np.concatenate([g[: max(1, len(g) * pct // 100)] for g in ranks])
            yield pct, str(seed), train.iloc[np.sort(positions)]
    yield 100, "full", train


def score(model, rows):
    values = model.predict(rows[INPUTS])
    if isinstance(values, pd.Series) and not values.index.equals(rows.index):
        raise ValueError("Prediction order changed.")
    return regression_metrics(rows.posted_rate, pd.Series(values, index=rows.index))


def measure(dev, root, reference):
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml")
    if tuple((len(f.train_idx), len(f.eval_idx)) for f in plan.folds) != SIZES:
        raise ValueError("Unexpected temporal folds.")
    records = []
    seen = set()
    for fold in plan.folds:
        dates = pd.to_datetime(dev.date)
        if not (
            dates.iloc[fold.train_idx].max()
            < dates.iloc[fold.eval_idx].min()
            <= dates.iloc[fold.eval_idx].max()
            < pd.Timestamp("2025-09-01")
        ):
            raise ValueError("Unsafe temporal split.")
        cols = ["load_id", *INPUTS, "posted_rate"]
        train, test = (
            dev.iloc[idx][cols].set_index("load_id", verify_integrity=True)
            for idx in (fold.train_idx, fold.eval_idx)
        )
        if seen.intersection(test.index) or not train.index.intersection(test.index).empty:
            raise ValueError("Overlapping shipment IDs.")
        seen.update(test.index)
        print(f"{fold.name} | training pool {len(train):,} | evaluating {len(test):,}", flush=True)
        for pct, seed, sample in subsets(train):
            for key in MODELS:
                model = build_candidate(key)
                model.fit(sample[INPUTS], sample.posted_rate)
                fit = score(model, sample)
                later = score(model, test)
                if pct == 100:
                    np.testing.assert_allclose(
                        later["mae"], reference.at[key, fold.name], atol=1e-4, rtol=0, err_msg=key
                    )
                records.append(
                    {
                        "model": key,
                        "fold": fold.name,
                        "pct": pct,
                        "seed": seed,
                        "train_n": len(sample),
                        "eval_n": len(test),
                        "train_mae": fit["mae"],
                        "eval_mae": later["mae"],
                        "gap": later["mae"] - fit["mae"],
                        "eval_bias": later["mean_bias"],
                        "eval_rmse": later["rmse"],
                    }
                )
    return pd.DataFrame(records)


def summarize(runs):
    # Average repeats first. Each evaluation shipment has equal weight at every size.
    folds = runs.groupby(["model", "pct", "fold"], as_index=False, sort=False).agg(
        train_n=("train_n", "first"),
        eval_n=("eval_n", "first"),
        repeats=("seed", "size"),
        train_mae=("train_mae", "mean"),
        eval_mae=("eval_mae", "mean"),
        gap=("gap", "mean"),
        eval_min=("eval_mae", "min"),
        eval_max=("eval_mae", "max"),
    )
    rows = []
    for (key, pct), group in folds.groupby(["model", "pct"], sort=False):
        if (
            group.eval_n.sum() != 29222
            or len(group) != 3
            or not group.repeats.eq(1 if pct == 100 else len(SEEDS)).all()
        ):
            raise ValueError("Incomplete development coverage.")
        rows.append(
            {
                "model": key,
                "pct": pct,
                "eval_n": 29222,
                "eval_mae": np.average(group.eval_mae, weights=group.eval_n),
            }
        )
    return folds, pd.DataFrame(rows)


def run(dev, root):
    out = root / "artifacts/metrics"
    reference = pd.read_csv(out / "fr006_shortlist.csv").set_index("model", verify_integrity=True)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        runs = measure(dev, root, reference)
    folds, pooled = summarize(runs)
    for row in pooled.loc[pooled.pct.eq(100)].itertuples():
        np.testing.assert_allclose(row.eval_mae, reference.at[row.model, "mae"], atol=1e-4, rtol=0)
    for name, frame in (("runs", runs), ("folds", folds), ("pooled", pooled)):
        frame.to_csv(out / f"fr010_learning_{name}.csv", index=False)
    print("Development MAE (USD). Gap = evaluation minus training. Percentages are nominal.")
    print(folds.round(4).to_string(index=False))
    print(pooled.pivot(index="pct", columns="model", values="eval_mae").round(4).to_string())
    print(f"[PASS] {len(runs)} fits. Full-size fold and pooled MAEs reproduced. Holdout excluded.")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
