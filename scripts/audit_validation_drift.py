"""FR-008. Compare input distributions without fitting or using posted prices."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import ks_2samp

from freight_rate.config import load_config
from freight_rate.data import load_datasets

NUMERIC = ["distance", "weight", "market_index"]
LANE = ["pickup", "delivery"]
COORDS = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
COLUMNS = [*COORDS, "load_id", "date", "equipment", *LANE, *NUMERIC]


def inputs(frame, start, end, size):
    data = frame[COLUMNS].copy()
    data["date"] = pd.to_datetime(data.date)
    if len(data) != size or set(data.date) != set(pd.date_range(start, end)):
        raise ValueError("Unexpected row count or calendar.")
    required = ["load_id", "equipment", "distance", *LANE]
    if data[required].isna().any().any() or not data.load_id.is_unique:
        raise ValueError("Missing required values or duplicate IDs.")
    if (
        data.distance.le(0).any()
        or np.isinf(data[NUMERIC].to_numpy(dtype=float, na_value=np.nan)).any()
    ):
        raise ValueError("Invalid distance or infinite input.")
    return data


def positive(frame, field):
    values = frame[field]
    return values.loc[values.gt(0)].astype(float)


def compare(reference, current, field):
    a, b = positive(reference, field), positive(current, field)
    if a.empty:
        raise ValueError(f"No valid reference for {field}")
    q1, q3 = a.quantile([0.25, 0.75])
    return {
        "rows": len(current),
        "valid": len(b),
        "missing": int(current[field].isna().sum()),
        "nonpositive": int(current[field].le(0).sum()),
        "reference_median": a.median(),
        "median": b.median(),
        "reference_q1": q1,
        "reference_q3": q3,
        "at_or_below_q1_pct": 100 * b.le(q1).mean(),
        "above_q3_pct": 100 * b.gt(q3).mean(),
        "outside_range_n": int((~b.between(a.min(), a.max())).sum()),
        "ks_distance": ks_2samp(a, b, method="asymp").statistic if len(b) else np.nan,
    }


def coverage(reference, current):
    result = {}
    for key, columns in {
        "pickup": ["pickup"],
        "delivery": ["delivery"],
        "lane": LANE,
        "equipment": ["equipment"],
        "lane_equipment": [*LANE, "equipment"],
    }.items():
        known = pd.MultiIndex.from_frame(reference[columns])
        observed = pd.MultiIndex.from_frame(current[columns])
        result[f"unseen_{key}_rows"] = int((~observed.isin(known)).sum())
    known_cities = set(reference.pickup) | set(reference.delivery)
    new = (~current.pickup.isin(known_cities)) | (~current.delivery.isin(known_cities))
    result["new_cities"] = len((set(current.pickup) | set(current.delivery)) - known_cities)
    result["new_city_rows"] = int(new.sum())
    coords = current[COORDS].to_numpy(dtype=float, na_value=np.nan)
    bad = ~(np.isfinite(coords) & (np.abs(coords) <= [90, 180, 90, 180])).all(axis=1)
    result["invalid_coord_rows"] = int(bad.sum())
    result["new_city_invalid_coord_rows"] = int((new & bad).sum())
    return result


def chart(periods, path):
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    for name, color in zip(
        ["Jan-Oct", "Sep-Oct", "Nov", "Dec"],
        ["#475569", "#c2601c", "#087b79", "#5441a3"],
        strict=True,
    ):
        x = positive(periods[name], "market_index").sort_values().to_numpy()
        if len(x):
            ax.step(
                x,
                100 * np.arange(1, len(x) + 1) / len(x),
                where="post",
                lw=2,
                color=color,
                label=f"{name} (n = {len(x):,})",
            )
    ax.set(xlabel="Market index", ylabel="Share at or below index (%)", ylim=(0, 101))
    ax.grid(axis="y", alpha=0.22)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Market index distribution by shipment period, 2025", weight="bold")
    fig.supxlabel(
        "Positive observed values only. September–October is part of January–October.", fontsize=10
    )
    fig.savefig(path, dpi=180)


def run(development, validation, root):
    if "posted_rate" in validation:
        raise ValueError("Unexpected validation target.")
    dev = inputs(development, "2025-01-01", "2025-10-31", 48000)
    val = inputs(validation, "2025-11-01", "2025-12-31", 12000)
    if dev.load_id.isin(val.load_id).any():
        raise ValueError("Shipment identifiers overlap.")
    periods = {
        "Jan-Oct": dev,
        "Jan-Aug": dev.loc[dev.date.dt.month.le(8)],
        "Sep-Oct": dev.loc[dev.date.dt.month.ge(9)],
        "Nov-Dec": val,
        "Nov": val.loc[val.date.dt.month.eq(11)],
        "Dec": val.loc[val.date.dt.month.eq(12)],
    }
    overview = []
    for name, d in periods.items():
        market = positive(d, "market_index")
        overview.append(
            {
                "period": name,
                "rows": len(d),
                "market_median": market.median(),
                "missing_pct": 100 * d.market_index.isna().mean(),
                "bad_weight_pct": 100 * (1 - len(positive(d, "weight")) / len(d)),
                **{str(k): 100 * v for k, v in d.equipment.value_counts(normalize=True).items()},
            }
        )
    overview = pd.DataFrame(overview)
    rows, counts = [], []
    for ref in ["Jan-Oct", "Jan-Aug", "Sep-Oct"]:
        for name in ["Nov-Dec", "Nov", "Dec"]:
            labels = {"reference": ref, "period": name}
            counts.append({**labels, **coverage(periods[ref], periods[name])})
            for field in NUMERIC:
                rows.append(
                    {**labels, "field": field, **compare(periods[ref], periods[name], field)}
                )
    drift = pd.DataFrame(rows)
    support = pd.DataFrame(counts)
    metrics = root / "artifacts/metrics"
    figures = root / "artifacts/figures"
    for folder in [metrics, figures]:
        folder.mkdir(parents=True, exist_ok=True)
    for suffix, table in [("overview", overview), ("numeric", drift), ("coverage", support)]:
        table.to_csv(metrics / f"fr008_drift_{suffix}.csv", index=False)
    chart(periods, figures / "33_validation_market.png")
    print("Period overview (equipment shares in percent)")
    print(overview.round(4).to_string(index=False))
    print("Distribution comparisons on valid values. KS ranges from 0 to 1.")
    print(drift.loc[drift.period.eq("Nov-Dec")].round(4).to_string(index=False))
    print("Shipment counts with unseen inputs")
    print(support.to_string(index=False))
    print("Input audit complete. No posted prices used, models fitted or predictions generated.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    datasets = load_datasets(load_config(project))
    run(datasets.development, datasets.validation, project)
