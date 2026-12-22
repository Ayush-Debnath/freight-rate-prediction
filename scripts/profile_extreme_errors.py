"""FR-006. Contrast dollar and relative misses with a historical peer check."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.splits import build_split_plan

BANDS = ["<250", "250–499", "500–999", "1,000–1,499", "1,500–1,999", "2,000+"]


def factor_miss(ratio):
    """Exploratory threshold for diagnosis after outcomes are known."""
    return ratio.lt(0.5) | ratio.gt(2.0)


def verify_ids(expected, actual):
    """Compare exact text values independent of index storage and ordering."""
    for name, ids in (("folds", expected), ("export", actual)):
        if ids.hasnans or not ids.is_unique or (ids.str.strip() == "").any():
            raise ValueError(f"Missing, blank or duplicate load IDs in {name}.")
    missing = set(expected) - set(actual)
    extra = set(actual) - set(expected)
    if missing or extra:
        raise ValueError(
            f"Shipment coverage mismatch. Missing from export: {len(missing)}, extra in export: {len(extra)}."
        )


def profile(dev, root):
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs" / "validation.yaml")
    path = root / "artifacts" / "metrics" / "fr006_extreme_detail.csv"
    saved = pd.read_csv(path, parse_dates=["date"], dtype={"load_id": "string"}).set_index(
        "load_id", verify_integrity=True
    )
    expected = pd.Index(
        pd.concat([dev.iloc[f.eval_idx]["load_id"] for f in plan.folds]).astype("string")
    )
    verify_ids(expected, saved.index)
    if len(saved) != 29222 or saved.index.hasnans:
        raise ValueError("Check the Step 8.9 prediction export.")
    chunks = []
    keys = ["equipment", "miles_band"]
    for fold in plan.folds:
        train = dev.iloc[fold.train_idx].copy()
        test = dev.iloc[fold.eval_idx].copy()
        if not pd.to_datetime(train.date).max() < pd.to_datetime(test.date).min() or pd.to_datetime(
            test.date
        ).max() >= pd.Timestamp("2025-09-01"):
            raise ValueError("Unexpected evaluation dates.")
        for block in (train, test):
            block["miles_band"] = pd.cut(
                block.distance, [0, 250, 500, 1000, 1500, 2000, np.inf], labels=BANDS, right=False
            )
            block["rpm"] = block.posted_rate / block.distance
        # Each peer median uses only shipments before the evaluation window.
        peers = train.groupby(keys, observed=True).rpm.agg(peer_rpm="median", peer_n="size")
        rows = test.join(peers, on=keys, validate="many_to_one").set_index(
            "load_id", verify_integrity=True
        )
        rows.index = rows.index.astype("string")
        check = saved.loc[rows.index]
        if not check.fold.eq(fold.name).all() or not pd.to_datetime(rows.date).eq(check.date).all():
            raise ValueError("Saved fold or date mismatch.")
        np.testing.assert_allclose(rows.posted_rate, check.posted_rate, rtol=0, atol=1e-6)
        rows["prediction"] = check.prediction
        values = rows[["rpm", "prediction", "peer_rpm", "posted_rate"]].to_numpy(
            dtype=float, na_value=np.nan
        )
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid inputs for ratio analysis.")
        rows["fold"] = fold.name
        chunks.append(rows)
    data = pd.concat(chunks, verify_integrity=True)
    verify_ids(data.index, saved.index)
    data["ae"] = (data.prediction - data.posted_rate).abs()
    np.testing.assert_allclose(data.ae.mean(), 104.4926, rtol=0, atol=0.001)
    top = data.sort_index().ae.nlargest(293).index
    data["dollar_tail"] = data.index.isin(top)
    if not data.dollar_tail.eq(saved.loc[data.index, "in_tail"]).all():
        raise ValueError("Dollar ranking disagrees with Step 8.9.")
    data["ratio"] = data.posted_rate / data.prediction
    data["factor"] = factor_miss(data.ratio)
    data["additional"] = data.factor & ~data.dollar_tail
    data["peer_factor"] = factor_miss(data.rpm / data.peer_rpm)
    data["weight_status"] = np.where(
        data.weight.isna() | data.weight.le(0), "Missing or nonpositive", "Positive"
    )
    data["market_status"] = np.where(data.market_index.isna(), "Missing", "Available")
    return data


def summarize(data, key):
    table = data.groupby(key, observed=True).agg(
        shipments=("ae", "size"),
        dollar_n=("dollar_tail", "sum"),
        factor_n=("factor", "sum"),
        additional_n=("additional", "sum"),
        mae=("ae", "mean"),
    )
    table["dollar_pct"] = 100 * table.dollar_n / table.shipments
    table["factor_pct"] = 100 * table.factor_n / table.shipments
    return table.rename_axis("segment").reset_index().assign(dimension=key)


def plot(table, path):
    fig = Figure(figsize=(11, 5), layout="constrained")
    ax = fig.subplots()
    x = np.arange(len(table))
    for offset, col, color, label in [
        (-0.19, "dollar_pct", "#155e75", "Largest 293 dollar errors"),
        (0.19, "factor_pct", "#c26019", "More than twofold difference"),
    ]:
        bars = ax.bar(x + offset, table[col], width=0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f%%", padding=3, fontsize=9)
    ax.set_xticks(x, table.segment)
    ax.set_xlabel("Shipment distance (miles)")
    ax.set_ylabel("Share of shipments in each distance band (%)")
    ax.set_ylim(0, table[["dollar_pct", "factor_pct"]].max().max() * 1.28)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper center", ncols=2, frameon=False)
    fig.suptitle(
        "Elastic Net pricing errors by distance   •   March–August 2025", weight="bold", fontsize=15
    )
    fig.supxlabel(
        "Groups can overlap. A twofold miss means the posted price is below half or above twice the prediction.",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)


def run(dev, root):
    data = profile(dev, root)
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    tables = [
        summarize(data, key)
        for key in ("miles_band", "equipment", "weight_status", "market_status", "fold")
    ]
    summary = pd.concat(tables, ignore_index=True)
    summary.to_csv(metrics / "fr006_profile_segments.csv", index=False)
    print(summary.round(4).to_string(index=False))
    cross = pd.crosstab(data.factor, data.peer_factor)
    cross.to_csv(metrics / "fr006_profile_peer_check.csv")
    print("\nTwofold misses against Elastic Net (rows) and historical peer RPM (columns)")
    print(cross)
    print("Smallest training peer group:", data.peer_n.min())
    print("Twofold misses:", data.factor.sum())
    print("Also in largest 293 dollar errors:", (data.factor & data.dollar_tail).sum())
    print("Additional misses below 1,000 miles:", (data.additional & data.distance.lt(1000)).sum())
    print("All shipments retained:", len(data))
    print("Full MAE (USD):", round(data.ae.mean(), 4))
    plot(tables[0], figures / "27_error_profiles.png")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
