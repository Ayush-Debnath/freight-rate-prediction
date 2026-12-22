"""Reconcile both exports and measure market sensitivity without changing prices."""

import numpy as np
import pandas as pd
import predict_december as december
import predict_validation as validation
from matplotlib.figure import Figure
from save_final_models import ROOT, load_models, sha
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS

BANDS = ["<250", "250-499", "500-999", "1000-1499", "1500-1999", "2000+"]


def bands(frame):
    return pd.cut(
        frame.distance, [0, 250, 500, 1000, 1500, 2000, np.inf], right=False, labels=BANDS
    )


def summarize(dev, frame, model):
    x = frame[INPUTS].copy()
    median = model.pipeline_.named_steps["features"].preprocessor_.market_median_
    np.testing.assert_allclose(median, dev.loc[dev.market_index.gt(0), "market_index"].median())
    with threadpool_limits(limits=1):
        base = model.predict(x)
        neutral = model.predict(x.assign(market_index=median))
    effect = base - neutral
    if not np.isfinite(effect).all():
        raise ValueError("Invalid sensitivity results.")
    np.testing.assert_allclose(base.round(2), frame.predicted_rate, rtol=0, atol=1e-7)
    np.testing.assert_allclose(effect[x.market_index.isna().to_numpy()], 0, rtol=0, atol=1e-7)
    known = set(dev.pickup) | set(dev.delivery)
    route = ["pickup", "delivery"]
    seen = pd.MultiIndex.from_frame(frame[route]).isin(pd.MultiIndex.from_frame(dev[route]))
    data = frame.assign(rpm=frame.predicted_rate / frame.distance, effect=effect)
    groups = {
        "all": pd.Series("All", index=frame.index),
        "month": pd.to_datetime(frame.date).dt.strftime("%Y-%m"),
        "equipment": frame.equipment,
        "miles": bands(frame),
        "city": (frame.pickup.isin(known) & frame.delivery.isin(known)).map(
            {True: "Known", False: "New"}
        ),
        "lane": pd.Series(np.where(seen, "Known", "New"), index=frame.index),
        "market": frame.market_index.isna().map({True: "Missing", False: "Present"}),
        "weight": (frame.weight.isna() | frame.weight.le(0)).map(
            {True: "Imputed", False: "Positive"}
        ),
    }
    rows = []
    for dimension, key in groups.items():
        for name, part in data.groupby(key, observed=True):
            price = part.predicted_rate
            rows.append(
                {
                    "dimension": dimension,
                    "group": str(name),
                    "n": len(part),
                    "min_usd": price.min(),
                    "median_usd": price.median(),
                    "mean_usd": price.mean(),
                    "max_usd": price.max(),
                    "median_rpm": part.rpm.median(),
                    "mean_effect_usd": part.effect.mean(),
                    "p95_abs_effect": part.effect.abs().quantile(0.95),
                }
            )
    summary = pd.DataFrame(rows)
    if not summary.groupby("dimension").n.sum().eq(len(data)).all():
        raise ValueError("Incomplete segment coverage.")
    print(f"Market reference {median:.4f}. Effect = fitted price minus price at reference index.")
    print("This is a sensitivity check, not an estimate of error.")
    return summary


def context(dev, scenario):
    van = dev.equipment.eq("Dry Van")
    lane = dev.pickup.eq("Lexington") & dev.delivery.eq("Fort Wayne")
    similar = dev.distance.between(324, 396) & dev.weight.between(28800, 35200)
    avg = scenario.predicted_rate.mean()
    rows = []
    for name, mask in [
        ("All-route peers", van & similar),
        ("Lane Dry Van", van & lane),
        ("Lane peers", van & lane & similar),
    ]:
        part = dev.loc[mask]
        ref = 360 * part.posted_rate / part.distance
        rows.append(
            {
                "history": name,
                "n": len(part),
                "q25_usd": ref.quantile(0.25),
                "median_usd": ref.median(),
                "q75_usd": ref.quantile(0.75),
                "december_mean": avg,
            }
        )
    return pd.DataFrame(rows)


def plot(summary, path):
    rows = summary.loc[summary.dimension.eq("miles")].set_index("group").loc[BANDS]
    fig = Figure(figsize=(11, 4.7), layout="constrained")
    left, right = fig.subplots(1, 2)
    pos = np.arange(len(rows))
    for ax, col, title in [
        (left, "median_usd", "Median predicted price (USD)"),
        (right, "mean_effect_usd", "Mean change from median index (USD)"),
    ]:
        values = rows[col]
        bars = ax.barh(pos, values, color="#106577" if ax is left else "#b45622", height=0.65)
        ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_yticks(pos, rows.index)
        ax.invert_yaxis()
        ax.margins(x=0.24)
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.axvline(0, color="#475569", lw=0.8)
    left.set_ylabel("Distance (miles)")
    fig.suptitle("Validation prices and market sensitivity by distance", weight="bold")
    fig.supxlabel(
        "12,000 loads   •   Right panel compares each price with the same load at index 1.0558. Actual prices are unknown.",
        fontsize=9,
    )
    fig.savefig(path, dpi=180)


def main():
    data = load_datasets(load_config(ROOT))
    models = load_models()
    path = ROOT / "validation_predictions.csv"
    files = [path, december.OUTPUT]
    before = [sha(p) for p in files]
    expected = validation.predict(models["validation"], data.validation, data.prediction_template)
    validation.verify(path, expected)
    fixed = december.predict(models["december"], data.december_inputs)
    december.verify(december.OUTPUT, fixed)
    frame = data.validation.merge(expected, on="load_id", validate="one_to_one", how="left")
    summary = summarize(data.development, frame, models["validation"])
    history = context(data.development, fixed)
    if before != [sha(p) for p in files]:
        raise ValueError("Submission files changed during the audit.")
    for suffix, table in [("segments", summary), ("december", history)]:
        table.to_csv(ROOT / f"artifacts/metrics/fr008_audit_{suffix}.csv", index=False)
        print(table.round(4).to_string(index=False))
    plot(summary, ROOT / "artifacts/figures/34_prediction_sensitivity.png")
    print("[PASS] Both exports reproduced and unchanged. No fitting or adjustment.")


if __name__ == "__main__":
    main()
