"""FR-006. Diagnose saved out-of-time errors without refitting or filtering models."""

from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

SOURCES = {
    "boosting": ["F10/price/EN", "F10/rpm/LGB-L1", "F10/rpm/XGB-L1", "F05/rpm/OLS"],
    "robust": ["F10/price/OLS", "F10/price/Huber"],
    "trees": ["F10/rpm/RF", "F10/rpm/HGB-L1"],
}
BASE = "F10/price/EN"


def read_predictions(metrics):
    """Align models by unique load ID and check dates, folds and target agreement."""
    meta = None
    predictions = {}
    for source, names in SOURCES.items():
        path = metrics / f"fr006_{source}_predictions.csv"
        chunks = pd.read_csv(path, chunksize=75000, parse_dates=["date"])
        frame = pd.concat([block.loc[block.model.isin(names)] for block in chunks])
        for name in names:
            rows = (
                frame.loc[frame.model.eq(name)]
                .set_index("load_id", verify_integrity=True)
                .sort_index()
            )
            if len(rows) != 29222 or rows.index.hasnans or rows.isna().any().any():
                raise ValueError(f"Invalid coverage for {name}")
            current = rows[["date", "fold", "posted_rate"]]
            if meta is None:
                meta = current
                expected = pd.date_range("2025-03-01", "2025-08-31")
                if not pd.DatetimeIndex(meta.date.unique()).sort_values().equals(expected):
                    raise ValueError("Expected March-August 2025 only.")
                fold = "Fold " + ((meta.date.dt.month - 1) // 2).astype(str)
                if not meta.fold.eq(fold).all():
                    raise ValueError("Incorrect temporal fold membership.")
            else:
                pd.testing.assert_frame_equal(meta, current, check_exact=True)
            values = rows[["posted_rate", "predicted_rate"]].to_numpy()
            if not np.isfinite(values).all() or (values <= 0).any():
                raise ValueError(f"Cannot calculate price ratios for {name}")
            error = rows.predicted_rate - rows.posted_rate
            np.testing.assert_allclose(error, rows.error, atol=1e-6)
            np.testing.assert_allclose(error.abs(), rows.absolute_error, atol=1e-6)
            predictions[name] = rows.predicted_rate
    return meta, pd.DataFrame(predictions)


def summarize(meta, predictions):
    errors = predictions.sub(meta.posted_rate, axis=0)
    absolute = errors.abs()
    squared = errors**2
    n = ceil(len(meta) / 100)
    # Sorted IDs break any exact ties at the cutoff deterministically.
    masks = absolute.rank(method="first", ascending=False).le(n)
    core = masks[BASE]
    board = pd.DataFrame(
        {
            "mae": absolute.mean(),
            "rmse": np.sqrt(squared.mean()),
            "bias": errors.mean(),
            "tail_n": masks.sum(),
            "tail_abs_pct": 100 * absolute.where(masks, 0).sum() / absolute.sum(),
            "tail_squared_pct": 100 * squared.where(masks, 0).sum() / squared.sum(),
            "shared_with_EN": masks.loc[core].sum(),
            "EN_tail_mae": absolute.loc[core].mean(),
        }
    ).rename_axis("model")
    np.testing.assert_allclose(board.at[BASE, "mae"], 104.4926, rtol=0, atol=0.001)
    e = errors[BASE]
    detail = meta.assign(
        prediction=predictions[BASE],
        error=e,
        absolute_error=e.abs(),
        ratio=meta.posted_rate / predictions[BASE],
        in_tail=core,
        models_in_tail=masks.sum(axis=1),
    )
    detail["group"] = np.select(
        [core & e.lt(0), core & e.gt(0)], ["Underpriced", "Overpriced"], default="Remaining"
    )
    groups = detail.groupby("group").agg(
        shipments=("error", "size"),
        mae=("absolute_error", "mean"),
        bias=("error", "mean"),
        median_actual_over_prediction=("ratio", "median"),
        total_error=("error", "sum"),
    )
    groups["squared_pct"] = 100 * squared[BASE].groupby(detail.group).sum() / squared[BASE].sum()
    monthly = detail.groupby(detail.date.dt.strftime("%Y-%m").rename("month")).agg(
        shipments=("error", "size"),
        tail_n=("in_tail", "sum"),
        mae=("absolute_error", "mean"),
        bias=("error", "mean"),
    )
    monthly["tail_pct"] = 100 * monthly.tail_n / monthly.shipments
    return board, groups, monthly, detail


def plot(detail, path):
    fig = Figure(figsize=(12, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    x = detail.absolute_error.sort_values(ascending=False).to_numpy()
    k = int(detail.in_tail.sum())
    for values, color, label in [
        (x, "#095e72", "Absolute error"),
        (x**2, "#bd591c", "Squared error"),
    ]:
        line = 100 * values.cumsum() / values.sum()
        left.plot(np.arange(1, len(x) + 1), line, color=color, label=label, lw=2.4)
        left.scatter(k, line[k - 1], color=color, zorder=4)
        left.annotate(
            f"{line[k - 1]:.1f}%",
            (k, line[k - 1]),
            xytext=(7, -14),
            textcoords="offset points",
            color=color,
        )
    left.axvline(k, color="#617283", ls="--", lw=1)
    left.set_xscale("log")
    left.set(
        xlabel="Largest errors included (log scale)",
        ylabel="Cumulative share (%)",
        title="How quickly error accumulates",
        ylim=(0, 106),
    )
    left.legend(loc="upper left", frameon=False)
    for label, color in [
        ("Remaining", "#9caeb8"),
        ("Underpriced", "#bd591c"),
        ("Overpriced", "#095e72"),
    ]:
        block = detail.loc[detail.group.eq(label)]
        right.scatter(
            block.prediction,
            block.posted_rate,
            s=8 if label == "Remaining" else 16,
            alpha=0.35 if label == "Remaining" else 0.78,
            color=color,
            label=f"{label} ({len(block):,})",
        )
    limit = detail.prediction.max() * 1.05
    right.plot([0, limit], [0, limit], ls="--", color="#172937", lw=1.2, label="Exact prediction")
    right.set(
        xlabel="Predicted price (USD)",
        ylabel="Posted price (USD)",
        title="Direction of the largest dollar errors",
        xlim=(0, limit),
        ylim=(0, None),
    )
    right.legend(frameon=False, loc="upper left", fontsize=9)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.15)
    fig.suptitle("Elastic Net pricing errors   •   March–August 2025", weight="bold", fontsize=16)
    fig.supxlabel(
        f"Highlighted shipments have the {k} largest absolute errors. All {len(x):,} shipments contribute to the scores.",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)


def main(root):
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    board, groups, monthly, detail = summarize(*read_predictions(metrics))
    for name, table in [("models", board), ("direction", groups), ("monthly", monthly)]:
        print(f"\n{name.upper()}")
        print(table.round(4).to_string())
        table.to_csv(metrics / f"fr006_extreme_{name}.csv")
    detail.sort_values("absolute_error", ascending=False).to_csv(
        metrics / "fr006_extreme_detail.csv"
    )
    print("Shipments in every model's top 1%:", detail.models_in_tail.eq(len(board)).sum())
    print("All scores retain every shipment. Group labels use observed prices for diagnosis only.")
    plot(detail, figures / "26_extreme_errors.png")


if __name__ == "__main__":
    main(Path(__file__).resolve().parents[1])
