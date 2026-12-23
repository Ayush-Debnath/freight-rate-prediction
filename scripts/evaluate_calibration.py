"""FR-011. Evaluate four fixed corrections using earlier unadjusted forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from review_calibration_bias import BLOCKS, aligned

BASES = ("EN", "LPD")
WINDOWS = (("Mar-Apr", "May-Jun"), ("May-Jun", "Jul-Aug"))


def correct(history, future):
    """Future contains only original predictions and dates, never current prices."""
    if set(future) != {"date", *BASES} or not history.date.max() < future.date.min():
        raise ValueError("Expected strictly later, unlabeled inputs.")
    if not history.index.intersection(future.index).empty:
        raise ValueError("Shipment overlap.")
    output = future[list(BASES)].copy()
    settings = []
    for name in BASES:
        delta = np.median(history.actual - history[name])
        factor = np.exp(np.median(np.log(history.actual / history[name])))
        output[name + "_add"] = future[name] + delta
        output[name + "_scale"] = future[name] * factor
        settings.append({"base": name, "add_usd": delta, "multiplier": factor})
    if not np.isfinite(output.to_numpy()).all() or (output <= 0).any().any():
        raise ValueError("Invalid prediction. Stop without clipping.")
    return output, settings


def forecast(data):
    results = []
    records = []
    for past, current in WINDOWS:
        history = data.loc[data.period.eq(past)]
        later = data.loc[data.period.eq(current)]
        if len(history) != BLOCKS[past] or len(later) != BLOCKS[current]:
            raise ValueError("Unexpected block coverage.")
        forecasts, settings = correct(history, later[["date", *BASES]])
        results.append(later[["date", "period", "actual"]].join(forecasts, validate="one_to_one"))
        records.extend({"source": past, "target": current, **row} for row in settings)
    frame = pd.concat(results, verify_integrity=True)
    if len(frame) != 19367 or not frame.date.between("2025-05-01", "2025-08-31").all():
        raise ValueError("Unexpected comparison dates or IDs.")
    return frame, pd.DataFrame(records)


def metrics(group):
    y = group.actual
    e = group.drop(columns=["date", "period", "actual"]).sub(y, axis=0)
    if not np.isfinite(e.to_numpy()).all() or not y.gt(0).all():
        raise ValueError("Invalid errors or prices.")
    a = e.abs()
    table = pd.DataFrame(
        {
            "n": len(y),
            "mae": a.mean(),
            "rmse": np.sqrt((e**2).mean()),
            "bias": e.mean(),
            "within_10_pct": 100 * a.le(0.10 * y, axis=0).mean(),
        }
    )
    for key in BASES:
        table[f"gain_vs_{key}"] = table.at[key, "mae"] - table.mae
    return table


def assess(frame):
    pooled = metrics(frame)
    ref = min(BASES, key=lambda name: pooled.at[name, "mae"])
    blocks = {p: metrics(frame.loc[frame.period.eq(p)]) for _, p in WINDOWS}
    months = {m: metrics(g) for m, g in frame.groupby(frame.date.dt.strftime("%Y-%m"))}
    if len(months) != 4:
        raise ValueError("Missing evaluation month.")
    gain = f"gain_vs_{ref}"
    checks = pooled.drop(index=list(BASES)).copy()
    checks["gain_vs_base"] = [
        row["gain_vs_" + name.split("_")[0]] for name, row in checks.iterrows()
    ]
    checks["blocks_ok"] = sum((b[gain] >= 0).astype(int) for b in blocks.values())
    checks["months_won"] = sum((m[gain] > 0).astype(int) for m in months.values())
    checks["rmse_ok"] = checks.rmse <= 1.01 * pooled.at[ref, "rmse"]
    checks["bias_ok"] = checks.bias.abs() <= abs(pooled.at[ref, "bias"])
    checks["metric_pass"] = (
        checks[gain].ge(2)
        & checks.blocks_ok.eq(2)
        & checks.months_won.ge(3)
        & checks.rmse_ok
        & checks.bias_ok
    )
    detail = pd.concat({"May-Aug": pooled, **blocks, **months}, names=["period", "model"])
    return ref, detail, checks.rename_axis("model")


def run(folder):
    frame, settings = forecast(aligned(folder))
    ref, detail, checks = assess(frame)
    settings.to_csv(folder / "fr011_calibration_settings.csv", index=False)
    detail.to_csv(folder / "fr011_calibration_metrics.csv")
    checks.to_csv(folder / "fr011_calibration_checks.csv")
    frame.to_csv(folder / "fr011_calibration_predictions.csv", index_label="load_id")
    print(settings.round(6).to_string(index=False))
    print(f"May-Aug pooled USD metrics. Stronger reference: {ref}. Positive gain lowers MAE.")
    print(detail.loc["May-Aug"].round(4).to_string())
    print("MAE gain relative to the stronger pooled reference (USD)")
    print(detail[f"gain_vs_{ref}"].unstack().round(4).to_string())
    print(checks.loc[:, "gain_vs_base":].round(4).to_string())
    print("[PASS] 19,367 unique shipments. Metric screening only. Frozen exports unchanged.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "artifacts/metrics")
