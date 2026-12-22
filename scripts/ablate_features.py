"""Compare freight feature groups with ordinary least squares on fixed temporal folds."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import run_experiments
from freight_rate.feature_pipeline import FreightFeatureTransformer

# Each comparison changes one feature group relative to the named parent.
# The intercept is fitted separately and is excluded from the feature count.
DESIGN = {
    "F00": ("Distance only", None, 1),
    "F0E": ("Equipment and mileage interactions", "F00", 5),
    "F01": ("Weight and quality flags", "F0E", 9),
    "F02": ("Log and square-root distance", "F01", 11),
    "F03": ("Geography", "F02", 19),
    "F04": ("Weekday indicators", "F03", 25),
    "F05": ("Cyclic weekday", "F03", 21),
    "F06": ("Market with weekday indicators", "F04", 26),
    "F07": ("Availability flag with weekdays", "F06", 27),
    "F08": ("Market with cyclic weekday", "F05", 22),
    "F09": ("Availability flag with cyclic weekday", "F08", 23),
    "F10": ("Market without calendar", "F03", 20),
    "F11": ("Availability flag without calendar", "F10", 21),
}


def build_models():
    """Use the same estimator, fold-specific transformations and no target filtering."""
    models = {}
    base = ["distance"]
    equipment = [*base, "Flatbed", "Flatbed_miles", "Reefer", "Reefer_miles"]
    for key, cols in [("F00", base), ("F0E", equipment)]:
        models[key] = make_pipeline(
            FreightFeatureTransformer(),
            ColumnTransformer([("select", "passthrough", cols)]),
            StandardScaler(),
            LinearRegression(),
        )
    for key in ("F01", "F02"):
        models[key] = make_pipeline(
            FreightFeatureTransformer(nonlinear=key == "F02"),
            StandardScaler(),
            LinearRegression(),
        )
    for calendar, codes in [
        ("none", ("F03", "F10", "F11")),
        ("weekday", ("F04", "F06", "F07")),
        ("cyclic", ("F05", "F08", "F09")),
    ]:
        for key, market in zip(codes, ("none", "interaction", "flagged"), strict=True):
            features = FreightFeatureTransformer(
                nonlinear=True, geography=True, calendar=calendar, market=market
            )
            models[key] = make_pipeline(
                features,
                StandardScaler(),
                LinearRegression(),
            )
    return {key: models[key] for key in DESIGN}


def compare(results):
    board = results.leaderboard.set_index("model", verify_integrity=True)
    by_fold = results.folds.pivot(index="model", columns="fold", values="eval_mae")
    if (
        set(board.index) != set(DESIGN)
        or by_fold.shape != (len(DESIGN), 3)
        or by_fold.isna().any().any()
    ):
        raise ValueError("Incomplete ablation results.")
    np.testing.assert_allclose(board.loc["F00", "mae"], 200.245609, atol=1e-4, rtol=0)
    predictions = results.predictions.pivot(
        index="load_id", columns="model", values="absolute_error"
    )
    if predictions.shape != (29222, len(DESIGN)) or predictions.isna().any().any():
        raise ValueError("Each model must cover the same 29,222 shipments.")
    records = []
    for key, (label, parent, count) in DESIGN.items():
        ref = parent or key
        gains = by_fold.loc[ref] - by_fold.loc[key]
        gain = board.at[ref, "mae"] - board.at[key, "mae"]
        np.testing.assert_allclose(gain, (predictions[ref] - predictions[key]).mean(), atol=1e-8)
        records.append(
            {
                "model": key,
                "parent": parent,
                "change": label,
                "features": count,
                "mae": board.at[key, "mae"],
                "mean_bias": board.at[key, "mean_bias"],
                "gain_usd": gain,
                "gain_pct": 100 * gain / board.at[ref, "mae"],
                "vs_distance_pct": 100 * (1 - board.at[key, "mae"] / board.at["F00", "mae"]),
                "folds_improved": int((gains > 0).sum()),
                **{f"{fold} gain": value for fold, value in gains.items()},
            }
        )
    return pd.DataFrame(records).set_index("model")


def plot_results(table, directory):
    directory.mkdir(exist_ok=True, parents=True)
    labels = [f"{key}   {label}" for key, label in table.change.items()]
    y = np.arange(len(table))
    fig = Figure(figsize=(12, 7), layout="constrained")
    ax = fig.subplots()
    colors = ["#0d9488" if key == table.mae.idxmin() else "#155e75" for key in table.index]
    bars = ax.barh(y, table.mae, color=colors, height=0.65)
    ax.bar_label(bars, labels=[f" ${x:.2f}" for x in table.mae], padding=3)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, table.mae.max() * 1.17)
    ax.xaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.set_xlabel("Mean absolute error per shipment (USD)  •  Lower is better")
    ax.set_title(
        "Each row names the feature group added to its parent in the comparison table.",
        loc="left",
        pad=12,
    )
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.2)
    fig.suptitle(
        "Freight pricing with linear regression  |  29,222 shipments, March–August 2025",
        fontsize=15,
        weight="bold",
    )
    fig.savefig(directory / "20_ablation_mae.png", dpi=180)

    changes = table.iloc[1:]
    values = changes[["Fold 1 gain", "Fold 2 gain", "Fold 3 gain", "gain_usd"]].to_numpy()
    fig = Figure(figsize=(12, 7), layout="constrained")
    ax = fig.subplots()
    # Compress large gains to keep small changes legible. Labels are exact to cents.
    scale = np.arcsinh(values)
    limit = max(abs(scale).max(), 1)
    ax.imshow(scale, cmap="BrBG", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(4), ["Mar–Apr", "May–Jun", "Jul–Aug", "Pooled"])
    ax.xaxis.tick_top()
    ax.set_yticks(
        range(len(changes)),
        [f"{row.parent} → {key}   {row.change}" for key, row in changes.iterrows()],
    )
    for (i, j), val in np.ndenumerate(values):
        ax.text(
            j,
            i,
            f"{val:+.2f}",
            ha="center",
            va="center",
            color="white" if abs(scale[i, j]) > 0.58 * limit else "#111827",
            weight="bold" if j == 3 else "normal",
        )
    ax.set_xlabel(
        "Positive values reduce MAE. Brown indicates an increase. Color intensity uses an asinh scale.",
        labelpad=14,
    )
    fig.suptitle(
        "Change in MAE from each feature addition (USD per shipment)", fontsize=16, weight="bold"
    )
    fig.savefig(directory / "21_ablation_fold_gains.png", dpi=180)


def main():
    root = Path(__file__).resolve().parents[1]
    dev = load_datasets(load_config(root)).development
    results = run_experiments(dev, root / "configs" / "validation.yaml", build_models())
    table = compare(results)
    metrics = root / "artifacts" / "metrics"
    results.save(metrics, "fr006_ablation")
    table.to_csv(metrics / "fr006_ablation_comparisons.csv")
    plot_results(table, root / "artifacts" / "figures")
    print("MAE reduction vs parent in USD. Positive means lower error.")
    print(table.drop(columns=["change", "gain_pct"]).round(4).to_string())
    print("\nPooled leaderboard")
    print(
        results.leaderboard[
            [
                "model",
                "mae",
                "rmse",
                "mean_bias",
                "worst_fold_mae",
                "within_10_pct",
                "nonpositive_predictions",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(f"Verified {len(table)} configurations on 29,222 shipments each.")


if __name__ == "__main__":
    main()
