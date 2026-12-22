"""Compare unfitted estimators on expanding temporal folds only."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.base import clone

from freight_rate.metrics import generalization_gaps, regression_metrics
from freight_rate.splits import build_split_plan

# Explicit allowlist keeps targets, quote signals and identifiers out of model inputs.
INPUTS = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
]


@dataclass(frozen=True)
class ExperimentResults:
    """Each prediction is unique by (model, load_id). Bias is predicted minus actual."""

    folds: pd.DataFrame
    predictions: pd.DataFrame
    leaderboard: pd.DataFrame

    def save(self, directory: Path, prefix: str) -> None:
        """Replace only this experiment's three generated CSV files on a rerun."""
        if not prefix or not prefix.replace("_", "").isalnum():
            raise ValueError("Use letters, digits and underscores for the prefix.")
        directory.mkdir(parents=True, exist_ok=True)
        for name in ("folds", "predictions", "leaderboard"):
            getattr(self, name).to_csv(directory / f"{prefix}_{name}.csv", index=False)


def _predict(model, X):
    start = perf_counter()
    raw = model.predict(X)
    seconds = perf_counter() - start
    if isinstance(raw, pd.Series) and not raw.index.equals(X.index):
        raise ValueError("Prediction index differs from the input shipment order.")
    values = np.asarray(raw, dtype=float)
    if values.shape != (len(X),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite prediction per shipment.")
    return pd.Series(values, index=X.index, name="predicted_rate"), seconds


def _partitions(development, config_path):
    """Validate every fold before fitting, using only IDs and dates for split planning."""
    meta = development[["load_id", "date"]]
    plan = build_split_plan(meta, config_path)
    dates = pd.to_datetime(meta["date"], errors="raise")
    reserved = dates.iloc[plan.holdout.eval_idx].min()
    if pd.isna(reserved) or reserved != pd.Timestamp("2025-09-01"):
        raise ValueError("Unexpected final holdout boundary.")
    seen = set()
    partitions = []
    for fold in plan.folds:
        train_dates = dates.iloc[fold.train_idx]
        eval_dates = dates.iloc[fold.eval_idx]
        if not train_dates.max() < eval_dates.min() <= eval_dates.max() < reserved:
            raise ValueError(f"Unsafe dates in {fold.name}.")
        ids = meta["load_id"].iloc[fold.eval_idx]
        if not ids.is_unique or seen.intersection(ids):
            raise ValueError("Repeated evaluation shipments.")
        seen.update(ids)
        partitions.append((fold.name, fold.train_idx, fold.eval_idx))
    expected = set(meta.loc[dates.ge("2025-03-01") & dates.lt(reserved), "load_id"])
    if not partitions or seen != expected:
        raise ValueError("Expected exact March-August 2025 evaluation coverage.")
    return partitions


def run_experiments(
    development: pd.DataFrame, config_path: Path, estimators: Mapping[str, object]
) -> ExperimentResults:
    """Clone each model per fold. Rank by MAE on concatenated out-of-time predictions."""
    if not estimators:
        raise ValueError("Provide at least one named estimator.")
    partitions = _partitions(development, config_path)
    rows, predictions = [], []
    for fold, train_idx, eval_idx in partitions:
        train = development.iloc[train_idx].set_index("load_id", verify_integrity=True)
        evaluation = development.iloc[eval_idx].set_index("load_id", verify_integrity=True)
        y_train, y_eval = train["posted_rate"], evaluation["posted_rate"]
        for name, estimator in estimators.items():
            model = clone(estimator)
            X_train, X_eval = train[INPUTS], evaluation[INPUTS]
            start = perf_counter()
            model.fit(X_train, y_train.copy())
            fit_seconds = perf_counter() - start
            pred_eval, predict_seconds = _predict(model, X_eval)
            pred_train, _ = _predict(model, X_train)
            training = regression_metrics(y_train, pred_train)
            testing = regression_metrics(y_eval, pred_eval)
            rows.append(
                {
                    "model": name,
                    "fold": fold,
                    "train_end": train["date"].max(),
                    "eval_start": evaluation["date"].min(),
                    "eval_end": evaluation["date"].max(),
                    **{f"train_{k}": v for k, v in training.items()},
                    **{f"eval_{k}": v for k, v in testing.items()},
                    **generalization_gaps(training, testing),
                    "fit_seconds": fit_seconds,
                    "eval_predict_seconds": predict_seconds,
                }
            )
            predictions.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "fold": fold,
                        "date": evaluation["date"],
                        "posted_rate": y_eval,
                        "predicted_rate": pred_eval,
                        "error": pred_eval - y_eval,
                        "absolute_error": (pred_eval - y_eval).abs(),
                    }
                ).reset_index()
            )

    folds = pd.DataFrame(rows)
    pooled = pd.concat(predictions, ignore_index=True)
    summary = []
    for name, group in pooled.groupby("model", sort=False):
        indexed = group.set_index("load_id", verify_integrity=True)
        scores = regression_metrics(indexed["posted_rate"], indexed["predicted_rate"])
        detail = folds.loc[folds["model"].eq(name)]
        summary.append(
            {
                "model": name,
                **scores,
                "mean_fold_mae": detail.eval_mae.mean(),
                "std_fold_mae": detail.eval_mae.std(),
                "worst_fold_mae": detail.eval_mae.max(),
                "mean_mae_gap": detail.mae_gap.mean(),
                "total_fit_seconds": detail.fit_seconds.sum(),
                "total_eval_predict_seconds": detail.eval_predict_seconds.sum(),
            }
        )
    board = pd.DataFrame(summary).sort_values(["mae", "model"], ignore_index=True)
    return ExperimentResults(folds, pooled, board)
