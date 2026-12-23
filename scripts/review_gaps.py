"""Decompose development MAE gaps without excluding any shipments."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from learning_curves import MODELS, SIZES
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.model_registry import build_candidate
from freight_rate.splits import build_split_plan


def profile(errors):
    """Rank each sample separately. Both contributions use the full denominator."""
    e = np.asarray(errors, dtype=float)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all():
        raise ValueError("Expected finite shipment errors.")
    a = np.sort(np.abs(e))
    k = (len(e) + 99) // 100
    return {
        "n": len(e),
        "tail_n": k,
        "mae": a.mean(),
        "bias": e.mean(),
        "median_ae": np.median(a),
        "rmse": np.sqrt(np.mean(e**2)),
        "tail": a[-k:].sum() / len(e),
        "rest": a[:-k].sum() / len(e),
    }


def evaluate(model, rows):
    predictions = model.predict(rows[INPUTS])
    if isinstance(predictions, pd.Series) and not predictions.index.equals(rows.index):
        raise ValueError("Prediction order changed.")
    values = np.asarray(predictions, dtype=float)
    if values.shape != (len(rows),):
        raise ValueError("Expected one price per shipment.")
    return profile(values - rows.posted_rate.to_numpy(dtype=float))


def run(dev, root):
    out = root / "artifacts/metrics"
    runs = pd.read_csv(out / "fr010_learning_runs.csv")
    ref = runs.loc[runs.pct.eq(100)].set_index(["model", "fold"], verify_integrity=True)
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml")
    if tuple((len(f.train_idx), len(f.eval_idx)) for f in plan.folds) != SIZES or len(ref) != 6:
        raise ValueError("Unexpected fold coverage.")
    dates = pd.to_datetime(dev.date)
    records = []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for f in plan.folds:
            if not (
                dates.iloc[f.train_idx].max()
                < dates.iloc[f.eval_idx].min()
                <= dates.iloc[f.eval_idx].max()
                < pd.Timestamp("2025-09-01")
            ):
                raise ValueError("Unsafe temporal split.")
            train, test = (
                dev.iloc[idx].set_index("load_id", verify_integrity=True)
                for idx in (f.train_idx, f.eval_idx)
            )
            for key in MODELS:
                model = build_candidate(key)
                model.fit(train[INPUTS], train.posted_rate)
                row = {"model": key, "fold": f.name}
                for part, rows in (("train", train), ("eval", test)):
                    row.update({f"{part}_{k}": v for k, v in evaluate(model, rows).items()})
                for metric in ("mae", "tail", "rest", "median_ae", "rmse", "bias"):
                    row[f"{metric}_gap"] = row[f"eval_{metric}"] - row[f"train_{metric}"]
                np.testing.assert_allclose(
                    row["tail_gap"] + row["rest_gap"], row["mae_gap"], rtol=0, atol=1e-9
                )
                old = ref.loc[(key, f.name)]
                fields = ["train_n", "eval_n", "train_mae", "eval_mae", "eval_bias", "eval_rmse"]
                np.testing.assert_allclose(
                    [row[c] for c in fields],
                    old[fields].to_numpy(float),
                    atol=1e-4,
                    rtol=0,
                    err_msg=f"{key} {f.name}",
                )
                records.append(row)
    result = pd.DataFrame(records).set_index(["model", "fold"]).sort_index()
    result.to_csv(out / "fr010_generalization_gaps.csv")
    print("USD per shipment. Gaps are evaluation minus training. Bias is predicted minus actual.")
    print(result[["train_mae", "eval_mae", "mae_gap", "tail_gap", "rest_gap"]].round(3).to_string())
    print(
        result[["train_median_ae", "eval_median_ae", "train_bias", "eval_bias", "rmse_gap"]]
        .round(3)
        .to_string()
    )
    print("Tail = largest 1% by absolute error, rounded up separately in each sample.")
    print("[PASS] Six full fits matched. All rows accounted for. Development folds only.")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
