"""FR-006. Reconcile six benchmark exports and shortlist on development folds only."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.metrics import regression_metrics
from freight_rate.splits import build_split_plan

RUNS = {"baselines": 3, "ablation": 13, "linear": 33, "robust": 18, "trees": 14, "boosting": 18}
MARKET = {"F06", "F07", "F08", "F09", "F10", "F11"}


def canonical(source, name):
    """Give repeated reference models one name across experiments."""
    if source == "baselines":
        return "F00/price/OLS" if name == "Distance Regression" else name
    if source == "ablation":
        return f"{name}/price/OLS"
    if source == "linear":
        code, estimator = name.split("/")
        return f"{code}/price/{estimator}"
    return "F10/price/EN-0.001-0.95" if name == "F10/price/EN" else name


def evaluation_rows(dev, root):
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs" / "validation.yaml")
    frame = pd.concat([dev.iloc[f.eval_idx].assign(fold=f.name) for f in plan.folds])
    frame["load_id"] = frame.load_id.astype("string")
    frame["date"] = pd.to_datetime(frame.date)
    dates = pd.date_range("2025-03-01", "2025-08-31")
    if len(frame) != 29222 or frame.load_id.isna().any() or set(frame.date) != set(dates):
        raise ValueError("Expected complete March-August evaluation coverage.")
    return frame.set_index("load_id", verify_integrity=True).sort_index()


def compare(frame, metrics):
    similar = (
        frame.equipment.eq("Dry Van")
        & frame.distance.between(324, 396)
        & frame.weight.between(28800, 35200)
    ).fillna(False)
    actual = frame.posted_rate.astype(float)
    seen, records, audit = {}, [], []
    for source, count in RUNS.items():
        prefix = f"fr006_{source}"
        board = pd.read_csv(metrics / f"{prefix}_leaderboard.csv").set_index(
            "model", verify_integrity=True
        )
        rows = pd.read_csv(
            metrics / f"{prefix}_predictions.csv",
            dtype={"load_id": "string"},
            parse_dates=["date"],
            usecols=["load_id", "model", "date", "fold", "posted_rate", "predicted_rate"],
        )
        if (
            len(board) != count
            or set(rows.model) != set(board.index)
            or len(rows) != count * len(frame)
        ):
            raise ValueError(f"Check {prefix} export coverage.")
        for name, block in rows.groupby("model", sort=False):
            key = canonical(source, name)
            block = block.set_index("load_id", verify_integrity=True).sort_index()
            if (
                not block.index.equals(frame.index)
                or not block.date.eq(frame.date).all()
                or not block.fold.eq(frame.fold).all()
            ):
                raise ValueError(f"ID, date or fold mismatch for {name}")
            np.testing.assert_allclose(block.posted_rate, actual, rtol=0, atol=1e-6)
            pred = block.predicted_rate
            scores = regression_metrics(actual, pred)
            for metric in ("mae", "rmse", "mean_bias"):
                np.testing.assert_allclose(
                    scores[metric], board.at[name, metric], rtol=0, atol=1e-5
                )
            audit.append({"source": source, "original": name, "model": key, "repeat": key in seen})
            if key in seen:
                np.testing.assert_allclose(pred, seen[key], rtol=0, atol=1e-4, err_msg=key)
                continue
            seen[key] = pred.to_numpy()
            errors = pred - actual
            folds = errors.abs().groupby(frame.fold).mean()
            local = errors[similar]
            records.append(
                {
                    "model": key,
                    "market": key.split("/")[0] in MARKET,
                    **scores,
                    **folds.to_dict(),
                    "worst_mae": folds.max(),
                    "similar_n": len(local),
                    "similar_mae": local.abs().mean(),
                    "similar_bias": local.mean(),
                }
            )
    ranked = pd.DataFrame(records).sort_values(["mae", "model"]).set_index("model")
    return ranked, pd.DataFrame(audit)


def select(ranked):
    picks = []
    for market in (True, False):
        pool = ranked.loc[ranked.market.eq(market) & ranked.nonpositive_predictions.eq(0)]
        criteria = {"Pooled MAE": "mae", "Worst fold": "worst_mae"}
        if not market:
            criteria["Comparable loads (diagnostic)"] = "similar_mae"
        for role, metric in criteria.items():
            picks.append((pool[metric].idxmin(), role))
        picks.append((pool.loc[pool.index.str.endswith("/price/OLS"), "mae"].idxmin(), "Price OLS"))
    roles = pd.DataFrame(picks, columns=["model", "role"]).groupby("model").role.agg(" + ".join)
    return ranked.join(roles, how="inner").sort_values(["market", "mae"], ascending=[False, True])


def plot(shortlist, path):
    fig = Figure(figsize=(11, 5.5), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, market in zip(axes, (True, False), strict=True):
        part = shortlist.loc[shortlist.market.eq(market)]
        y = np.arange(len(part))
        for k, (label, color) in enumerate(
            zip(["Mar–Apr", "May–Jun", "Jul–Aug"], ["#147383", "#cc6911", "#7653ad"], strict=True)
        ):
            ax.scatter(part[f"Fold {k + 1}"], y + (k - 1) * 0.18, label=label, color=color, s=48)
        ax.scatter(part.mae, y, marker="D", color="#15253b", s=38, label="Pooled")
        ax.set_yticks(y, part.index)
        ax.set_ylim(len(part) - 0.5, -0.5)
        ax.set_title("With market index" if market else "Without market index", loc="left")
        ax.grid(axis="x", alpha=0.2)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].legend(ncols=4, loc="upper right", frameon=False, fontsize=9)
    fig.suptitle("Freight model shortlist   •   March–August 2025", weight="bold", fontsize=16)
    fig.supxlabel("Mean absolute error (USD per shipment)   •   Lower is better", fontsize=10)
    fig.savefig(path, dpi=180)


def run(dev, root):
    metrics = root / "artifacts" / "metrics"
    ranked, audit = compare(evaluation_rows(dev, root), metrics)
    shortlist = select(ranked)
    print(
        f"Verified {len(audit)} entries, {audit.repeat.sum()} repeats and {len(ranked)} distinct configurations."
    )
    cols = [
        "role",
        "mae",
        "Fold 1",
        "Fold 2",
        "Fold 3",
        "mean_bias",
        "similar_n",
        "similar_mae",
        "similar_bias",
    ]
    print(shortlist[cols].round(4).to_string())
    for label, table in [("ranking", ranked), ("shortlist", shortlist), ("references", audit)]:
        table.to_csv(metrics / f"fr006_{label}.csv", index=label != "references")
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    plot(shortlist, figures / "28_model_shortlist.png")
    print(
        "All scores include every evaluation shipment. Comparable loads are a separate diagnostic."
    )


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
