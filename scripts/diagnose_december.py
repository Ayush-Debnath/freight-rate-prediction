"""Report September and October errors for the fixed December shipment profile."""

from pathlib import Path

import numpy as np
import pandas as pd
from diagnose_holdout import RPM, load_frames
from matplotlib.figure import Figure

from freight_rate.config import load_config
from freight_rate.data import load_datasets

MODELS = (RPM, "F05/price/OLS", "F05/rpm/XGB-L2")


def groups(frame):
    dry = frame.equipment.eq("Dry Van")
    lane = dry & frame.pickup.eq("Lexington") & frame.delivery.eq("Fort Wayne")
    nearby = dry & frame.distance.between(324, 396) & frame.weight.between(28800, 35200)
    return {
        "All shipments": frame,
        "Dry Van": frame.loc[dry],
        "Comparable": frame.loc[nearby],
        "September peers": frame.loc[nearby & frame.date.dt.month.eq(9)],
        "October peers": frame.loc[nearby & frame.date.dt.month.eq(10)],
        "Lane Dry Van": frame.loc[lane],
        "Lane comparable": frame.loc[lane & nearby],
    }


def score(data, model):
    error = data[model] - data.posted_rate
    absolute = error.abs()
    return {
        "n": len(data),
        "days": data.date.nunique(),
        "routes": len(data[["pickup", "delivery"]].drop_duplicates()),
        "mae": absolute.mean(),
        "median_ae": absolute.median(),
        "bias": error.mean(),
        "within_10_pct": 100 * absolute.le(0.1 * data.posted_rate).mean(),
    }


def draw(peers, path):
    fig = Figure(figsize=(11, 4.5), layout="constrained")
    left, right = fig.subplots(1, 2)
    errors = peers[RPM] - peers.posted_rate
    for month, color in zip([9, 10], ["#155e75", "#0a8477"], strict=True):
        values = errors.loc[peers.date.dt.month.eq(month)]
        label = "September" if month == 9 else "October"
        left.scatter(
            np.arange(1, len(values) + 1),
            values.sort_values(),
            s=23,
            color=color,
            label=f"{label} (n = {len(values)})",
        )
    left.set_yscale("symlog", linthresh=50)
    left.set_yticks(
        [-3000, -1000, -300, -100, -50, 0, 50],
        labels=["−3,000", "−1,000", "−300", "−100", "−50", "0", "50"],
    )
    left.axhline(0, color="#263142", ls="--", lw=1)
    left.set_ylabel("Predicted minus posted rate (USD)")
    left.set_xlabel("Rank within month, from lowest signed error")
    left.legend(frameon=False, loc="lower right")
    left.set_title("Signed errors • linear within ±$50, log beyond")
    ordered = errors.abs().sort_values(ascending=False)
    share = 100 * ordered.cumsum() / ordered.sum()
    right.plot(np.arange(1, len(share) + 1), share, color="#155e75", lw=2.5)
    right.scatter(2, share.iloc[1], color="#bd5216", zorder=3)
    right.annotate(
        f"Two largest misses account for {share.iloc[1]:.1f}%",
        (2, share.iloc[1]),
        xytext=(9, 62),
        arrowprops={"arrowstyle": "->"},
    )
    right.set_ylim(0, 105)
    right.set_xlabel("Number of largest absolute errors included")
    right.set_ylabel("Cumulative share of absolute error (%)")
    right.set_title("How much the largest misses contribute")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("RPM OLS on comparable Dry Van shipments across all routes", weight="bold")
    fig.supxlabel("September–October 2025   •   324–396 miles and 28,800–35,200 lb", fontsize=10)
    fig.savefig(path, dpi=180)
    print("Largest two signed errors (USD):", errors.loc[ordered.index[:2]].round(2).tolist())
    print(f"Share of absolute error: {share.iloc[1]:.2f}%")


def run(dev, root):
    train, test = load_frames(dev, root)
    parts = groups(test)
    history = groups(train)
    if len(history["Comparable"]) != 309 or len(history["Lane Dry Van"]) != 17:
        raise ValueError("Historical cohort differs from EDA.")
    if not all(len(parts[name]) for name in ("September peers", "October peers")):
        raise ValueError("Missing peer coverage.")
    if (test[[*MODELS, "posted_rate"]] <= 0).any().any():
        raise ValueError("Expected positive prices.")
    report = pd.DataFrame(
        [
            {"model": model, "segment": name, **score(data, model)}
            for model in MODELS
            for name, data in parts.items()
        ]
    )
    support = pd.DataFrame(
        [
            {"segment": key, "Jan_Aug": len(history[key]), "Sep_Oct": len(parts[key])}
            for key in (
                "All shipments",
                "Dry Van",
                "Comparable",
                "Lane Dry Van",
                "Lane comparable",
            )
        ]
    )
    print(support.to_string(index=False))
    print(report.round(4).to_string(index=False, na_rep="N/A"))
    print("Segments overlap. Positive bias indicates overprediction.")
    print("No fitting, model changes or December predictions.")
    metrics = root / "artifacts/metrics"
    support.to_csv(metrics / "fr007_december_support.csv", index=False)
    report.to_csv(metrics / "fr007_december_errors.csv", index=False)
    figures = root / "artifacts/figures"
    figures.mkdir(exist_ok=True, parents=True)
    draw(parts["Comparable"], figures / "32_december_peers.png")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
