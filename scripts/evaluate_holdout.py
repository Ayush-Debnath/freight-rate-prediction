"""FR-007. Report the six prespecified models on September and October 2025."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from check_selection import check_selection
from matplotlib.figure import Figure
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS
from freight_rate.metrics import regression_metrics
from freight_rate.model_registry import CANDIDATES, build_candidate
from freight_rate.splits import build_split_plan

CHECKPOINT = "7546531097486514d765925ce2bf942bed880904"


def split_data(dev, root, plan):
    split = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml").holdout
    train, test = [
        dev.iloc[i].copy().set_index("load_id", verify_integrity=True)
        for i in (split.train_idx, split.eval_idx)
    ]
    if train.index.hasnans or test.index.hasnans or not train.index.intersection(test.index).empty:
        raise ValueError("Check shipment identifiers.")
    if len(train) + len(test) != len(dev):
        raise ValueError("Incomplete holdout split.")
    for part, size, start, end in [
        (train, plan["train_rows"], "2025-01-01", plan["train_end"]),
        (test, plan["rows"], plan["start"], plan["end"]),
    ]:
        part["date"] = pd.to_datetime(part.date)
        if (
            len(part) != size
            or part.date.isna().any()
            or set(part.date) != set(pd.date_range(start, end))
        ):
            raise ValueError("Unexpected dates or split sizes.")
    return train, test


def scores(y, p):
    result = dict(regression_metrics(y, p))
    ae = (p - y).abs()
    result.update(
        p90_ae=ae.quantile(0.90),
        p99_ae=ae.quantile(0.99),
        within_5_pct=100 * ae.le(0.05 * y).mean(),
        within_20_pct=100 * ae.le(0.20 * y).mean(),
    )
    return result


def evaluate(dev, root):
    settings = yaml.safe_load((root / "configs/model_selection.yaml").read_text(encoding="utf-8"))
    previous = pd.read_csv(root / "artifacts/metrics/fr006_shortlist.csv")
    check_selection(settings, previous)
    cv = previous.set_index("model", verify_integrity=True)
    train, test = split_data(dev, root, settings["holdout"])
    jobs = []
    for track, spec in settings["tracks"].items():
        jobs.append((track, "primary", spec["primary"]))
        jobs.extend((track, "comparison", name) for name in spec["comparisons"])
    if len(jobs) != 6 or {job[2] for job in jobs} != set(CANDIDATES):
        raise ValueError("Incomplete frozen candidate list.")
    jobs.sort(key=lambda job: job[1] != "primary")
    outputs = []
    x = train[INPUTS]
    y = train.posted_rate.astype(float)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for track, role, name in jobs:
            print(f"Fitting {name} ({role})", flush=True)
            model = build_candidate(name).fit(x, y)
            fitted = pd.Series(model.predict(x), index=train.index)
            features = test[INPUTS]
            if track == "december":
                features = features.drop(columns="market_index")
            pred = pd.Series(model.predict(features), index=test.index)
            outputs.append((track, role, name, scores(y, fitted), pred))
    # Only score after every candidate has generated predictions.
    actual = test.posted_rate.astype(float)
    summary, monthly, details = [], [], []
    for track, role, name, insample, pred in outputs:
        labels = {"track": track, "role": role, "model": name}
        stats = scores(actual, pred)
        reference = cv.at[name, "mae"]
        summary.append(
            {
                **labels,
                **stats,
                "train_mae": insample["mae"],
                "train_rmse": insample["rmse"],
                "train_r2": insample["r2"],
                "mae_gap": stats["mae"] - insample["mae"],
                "rmse_gap": stats["rmse"] - insample["rmse"],
                "cv_mae": reference,
                "mae_change_usd": stats["mae"] - reference,
                "mae_change_pct": 100 * (stats["mae"] / reference - 1),
                "selection_checkpoint": CHECKPOINT,
            }
        )
        for month, group in actual.groupby(test.date.dt.strftime("%Y-%m")):
            monthly.append({**labels, "month": month, **scores(group, pred.loc[group.index])})
        details.append(
            pd.DataFrame(
                {
                    **labels,
                    "date": test.date,
                    "posted_rate": actual,
                    "predicted_rate": pred,
                    "error": pred - actual,
                    "absolute_error": (pred - actual).abs(),
                }
            ).reset_index()
        )
    detail = pd.concat(details, ignore_index=True)
    if len(detail) != 6 * 9523 or detail.duplicated(["model", "load_id"]).any():
        raise ValueError("Incomplete or duplicated evaluation predictions.")
    return pd.DataFrame(summary), pd.DataFrame(monthly), detail


def plot(summary, path):
    fig = Figure(figsize=(12, 5.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, track in zip(axes, ["validation", "december"], strict=True):
        rows = summary.loc[summary.track.eq(track)].set_index("model")
        labels = (
            ["Elastic Net", "OLS", "Ridge"]
            if track == "validation"
            else ["RPM OLS", "Price OLS", "RPM XGBoost"]
        )
        x = np.arange(3)
        for dx, col, color, label in [
            (-0.19, "cv_mae", "#67768b", "Development CV"),
            (0.19, "mae", "#087e77", "Holdout"),
        ]:
            bars = ax.bar(x + dx, rows[col], 0.36, color=color, label=label)
            ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        ax.set_xticks(x, [labels[0] + "\n(primary)", *labels[1:]])
        ax.set_title("With market index" if track == "validation" else "Without market index")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.18)
        ax.set_ylim(0, summary[["mae", "cv_mae"]].max().max() * 1.25)
    axes[0].set_ylabel("Mean absolute error (USD per shipment)")
    axes[0].legend(ncols=2, frameon=False, loc="upper center")
    fig.suptitle("Freight pricing error on later shipments", weight="bold", fontsize=16)
    fig.supxlabel(
        "Development CV covers March–August 2025 (29,222 loads). Holdout covers September–October (9,523 loads).",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)


def report(results, root):
    summary, monthly, detail = results
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for suffix, table in [("summary", summary), ("monthly", monthly), ("predictions", detail)]:
        table.to_csv(metrics / f"fr007_holdout_{suffix}.csv", index=False)
    plot(summary, figures / "29_holdout_performance.png")
    print("\nHOLDOUT RESULTS (USD)")
    print(
        summary[
            [
                "model",
                "role",
                "mae",
                "rmse",
                "r2",
                "mean_bias",
                "within_10_pct",
                "nonpositive_predictions",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print("\nERROR CHANGES (positive means higher error)")
    print(
        summary[["model", "train_mae", "mae_gap", "cv_mae", "mae", "mae_change_pct"]]
        .round(4)
        .to_string(index=False)
    )
    print("\nPRIMARY MODELS BY MONTH")
    print(
        monthly.loc[
            monthly.role.eq("primary"), ["model", "month", "n", "mae", "mean_bias", "within_10_pct"]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"Verified {len(detail):,} model-shipment rows. Primary assignments unchanged.")
    if summary.nonpositive_predictions.sum():
        print("WARNING: Investigate nonpositive predictions before submission.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    report(evaluate(load_datasets(load_config(project)).development, project), project)
