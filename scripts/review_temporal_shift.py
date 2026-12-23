"""Separate same-period fit gaps from later-period changes on development folds."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from learning_curves import MODELS, SIZES
from scipy.stats import ks_2samp
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.model_registry import build_candidate
from freight_rate.splits import build_split_plan


def partitions(history):
    """Hold out each historical row once, with each day in all four groups."""
    rng = np.random.default_rng(42)
    groups = np.full(len(history), -1)
    for positions in history.groupby("date", sort=True).indices.values():
        if len(positions) < 4:
            raise ValueError("Need four shipments per training day.")
        groups[rng.permutation(positions)] = np.arange(len(positions)) % 4
    if (groups < 0).any():
        raise ValueError("Incomplete partition.")
    for k in range(4):
        yield history.iloc[groups != k], history.iloc[groups == k]


def errors(model, rows):
    raw = model.predict(rows[INPUTS])
    if isinstance(raw, pd.Series) and not raw.index.equals(rows.index):
        raise ValueError("Prediction alignment failed.")
    values = np.asarray(raw, dtype=float)
    if values.shape != (len(rows),) or not np.isfinite(values).all():
        raise ValueError("Expected one finite price per shipment.")
    return pd.Series(values - rows.posted_rate.to_numpy(dtype=float), index=rows.index)


def reweight(history, later, same):
    """Standardize historical out-of-sample MAE to later equipment and distance shares."""

    def cells(frame):
        return pd.DataFrame(
            {
                "equipment": frame.equipment,
                "band": pd.cut(
                    frame.distance,
                    [0, 250, 500, 1000, 1500, 2000, np.inf],
                    right=False,
                    labels=False,
                ),
            }
        )

    a, b = cells(history), cells(later)
    if a.isna().any().any() or b.isna().any().any():
        raise ValueError("Incomplete shipment groups.")
    means = a.assign(ae=same.abs()).groupby(["equipment", "band"], observed=True).ae.mean()
    weights = b.groupby(["equipment", "band"], observed=True).size()
    matched = means.reindex(weights.index)
    if matched.isna().any() or weights.sum() != len(later):
        raise ValueError("Unsupported later shipments.")
    return float(np.average(matched, weights=weights))


def compare(history, later, key):
    fit, same, future = [], [], []
    for train, probe in partitions(history):
        model = build_candidate(key)
        model.fit(train[INPUTS], train.posted_rate)
        fit.append(errors(model, train).abs())
        same.append(errors(model, probe))
        future.append(errors(model, later))
    held = pd.concat(same, verify_integrity=True).loc[history.index]
    if len(held) != len(history) or not np.isfinite(held).all():
        raise ValueError("Incomplete historical coverage.")
    # Average losses, not predictions. Each later load is scored by all four fits.
    later_errors = pd.concat(future, axis=1)
    train_mae = pd.concat(fit).mean()
    same_mae = held.abs().mean()
    future_mae = later_errors.abs().to_numpy().mean()
    adjusted = reweight(history, later, held)
    return {
        "fit_mae": train_mae,
        "same_mae": same_mae,
        "later_mae": future_mae,
        "fit_gap": same_mae - train_mae,
        "time_gap": future_mae - same_mae,
        "mix_part": adjusted - same_mae,
        "within_part": future_mae - adjusted,
        "same_bias": held.mean(),
        "later_bias": later_errors.to_numpy().mean(),
    }


def run(dev, root):
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml")
    if tuple((len(f.train_idx), len(f.eval_idx)) for f in plan.folds) != SIZES:
        raise ValueError("Unexpected development folds.")
    records = []
    dates = pd.to_datetime(dev.date)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for fold in plan.folds:
            if not (
                dates.iloc[fold.train_idx].max()
                < dates.iloc[fold.eval_idx].min()
                <= dates.iloc[fold.eval_idx].max()
                < pd.Timestamp("2025-09-01")
            ):
                raise ValueError("Unsafe dates.")
            history, later = (
                dev.iloc[idx].set_index("load_id", verify_integrity=True)
                for idx in (fold.train_idx, fold.eval_idx)
            )
            market = [frame.market_index.dropna() for frame in (history, later)]
            ks = ks_2samp(*market, method="asymp").statistic
            for key in MODELS:
                print(f"{fold.name} | {key}", flush=True)
                records.append(
                    {
                        "fold": fold.name,
                        "model": key,
                        "history_n": len(history),
                        "later_n": len(later),
                        "market_ks": ks,
                        **compare(history, later, key),
                    }
                )
    report = pd.DataFrame(records).set_index(["model", "fold"]).sort_index()
    if not np.isfinite(report.to_numpy()).all():
        raise ValueError("Nonfinite results.")
    np.testing.assert_allclose(
        report.mix_part + report.within_part, report.time_gap, atol=1e-9, rtol=0
    )
    out = root / "artifacts/metrics"
    out.mkdir(parents=True, exist_ok=True)
    report.to_csv(out / "fr010_temporal_shift.csv")
    print("MAE in USD. Fit gap = same-period unseen minus fitted. Time gap = later minus unseen.")
    print(report[["fit_mae", "same_mae", "later_mae", "fit_gap", "time_gap"]].round(3).to_string())
    print(
        "Time gap = equipment/distance mix + within-group change. Market KS uses observed values."
    )
    print(
        report[["mix_part", "within_part", "market_ks", "same_bias", "later_bias"]]
        .round(4)
        .to_string()
    )
    print("[PASS] 24 diagnostic fits. Historical interpolation only for same-period checks.")
    print("No holdout scoring, submission changes or model selection.")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
