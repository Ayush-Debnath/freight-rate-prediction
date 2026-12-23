"""FR-011. Reconcile saved forecasts and audit the frozen metric screen without fitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from review_calibration_bias import aligned

FILES = {
    "calibration": ["EN_add", "EN_scale", "LPD_add", "LPD_scale"],
    "distance": ["EN_hinges"],
    "market_removal": ["EN_no_market"],
    "price_huber": ["EN_huber"],
    "interactions": ["EN_equipment"],
    "blend": ["EN_LPD25", "EN_LPD50"],
}
BASES = ["EN", "LPD"]
MONTHS = ["2025-05", "2025-06", "2025-07", "2025-08"]


def verify_formulas(original, rows):
    for source, target in (("Mar-Apr", "May-Jun"), ("May-Jun", "Jul-Aug")):
        previous = original.loc[original.period.eq(source)]
        current = rows.loc[rows.period.eq(target)]
        if not previous.date.max() < current.date.min():
            raise ValueError("Invalid calibration chronology.")
        for key in BASES:
            shift = (previous.actual - previous[key]).median()
            multiplier = np.exp(np.log(previous.actual / previous[key]).median())
            np.testing.assert_allclose(
                current[key + "_add"], current[key] + shift, atol=1e-7, rtol=0
            )
            np.testing.assert_allclose(
                current[key + "_scale"], current[key] * multiplier, atol=1e-7, rtol=0
            )
    for name, w in (("EN_LPD25", 0.25), ("EN_LPD50", 0.50)):
        expected = rows.EN ** (1 - w) * rows.LPD**w
        np.testing.assert_allclose(rows[name], expected, atol=1e-7, rtol=0)


def collect(folder):
    original = aligned(folder)
    rows = original.loc[original.period.isin(["May-Jun", "Jul-Aug"])].copy()
    common = ["date", "period", "actual", *BASES]
    if len(rows) != 19367 or not rows.index.is_unique:
        raise ValueError("Unexpected reference coverage.")
    for tag, names in FILES.items():
        data = pd.read_csv(
            folder / f"fr011_{tag}_predictions.csv", parse_dates=["date"], dtype={"load_id": str}
        ).set_index("load_id", verify_integrity=True)
        if set(data.columns) != set(common + names) or set(data.index) != set(rows.index):
            raise ValueError(f"Unexpected columns or loads in {tag}")
        data = data.loc[rows.index]
        pd.testing.assert_frame_equal(
            rows[common], data[common], check_exact=False, rtol=0, atol=1e-8
        )
        values = data[names].to_numpy(float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid predictions in {tag}")
        rows[names] = data[names]
    verify_formulas(original, rows)
    return rows


def screen(rows):
    names = [name for group in FILES.values() for name in group]
    errors = rows[BASES + names].sub(rows.actual, axis=0)
    losses = errors.abs()
    mae = losses.mean()
    ref = min(BASES, key=lambda key: mae[key])
    months = rows.date.dt.strftime("%Y-%m")
    if sorted(months.unique()) != MONTHS:
        raise ValueError("Expected four evaluation months.")
    gains = losses[names].rsub(losses[ref], axis=0)
    monthly = gains.groupby(months).mean()
    blocks = gains.groupby(rows.period).mean()
    omitted = pd.DataFrame({month: gains.loc[months.ne(month)].mean() for month in MONTHS})
    rmse = np.sqrt(errors.pow(2).mean())
    bias = errors.mean()
    table = pd.DataFrame(
        {
            "mae": mae,
            "rmse": rmse,
            "bias": bias,
            "within_10_pct": 100 * losses.le(rows.actual * 0.1, axis=0).mean(),
            "gain_vs_EN": mae.EN - mae,
            "gain_vs_LPD": mae.LPD - mae,
        }
    ).loc[names]
    table["n"] = len(rows)
    table["gain_ok"] = table["gain_vs_" + ref] >= 2
    table["blocks_ok"] = blocks.ge(0).sum()
    table["months_won"] = monthly.gt(0).sum()
    table["rmse_ok"] = table.rmse <= 1.01 * rmse[ref]
    table["bias_ok"] = table.bias.abs() <= abs(bias[ref])
    table["metric_pass"] = (
        table.gain_ok
        & table.blocks_ok.eq(2)
        & table.months_won.ge(3)
        & table.rmse_ok
        & table.bias_ok
    )
    table["worst_block"] = losses.groupby(rows.period).mean().max()
    table["omit_min"] = omitted.min(axis=1)
    table["omit_max"] = omitted.max(axis=1)
    table = table.rename_axis("model").reset_index().sort_values(["mae", "worst_block", "model"])
    return (
        ref,
        table.set_index("model"),
        monthly.T.rename_axis("model"),
        omitted.rename_axis("model"),
    )


def run(folder):
    ref, table, monthly, omitted = screen(collect(folder))
    flags = ["rmse_ok", "bias_ok", "metric_pass"]
    numeric = [
        "n",
        "mae",
        "rmse",
        "bias",
        "within_10_pct",
        "gain_vs_EN",
        "gain_vs_LPD",
        "blocks_ok",
        "months_won",
    ]
    for tag, names in FILES.items():
        saved = pd.read_csv(folder / f"fr011_{tag}_checks.csv").set_index(
            "model", verify_integrity=True
        )
        if set(saved.index) != set(names):
            raise ValueError(f"Unexpected checks in {tag}")
        np.testing.assert_allclose(
            saved.loc[names, numeric].to_numpy(float),
            table.loc[names, numeric].to_numpy(float),
            atol=1e-7,
            rtol=0,
            err_msg=tag,
        )
        pd.testing.assert_frame_equal(saved.loc[names, flags], table.loc[names, flags])
    for label, report in (("summary", table), ("monthly", monthly), ("omit_month", omitted)):
        report.to_csv(folder / f"fr011_audit_{label}.csv")
    print(f"19,367 paired loads. Positive gains favor challenger over {ref}.")
    print(
        table[
            [
                "mae",
                "gain_vs_" + ref,
                "blocks_ok",
                "months_won",
                "rmse_ok",
                "bias_ok",
                "metric_pass",
            ]
        ]
        .round(4)
        .to_string()
    )
    print("Pooled gains after omitting the named month. Fixed reference, no refitting.")
    print(omitted.loc[table.index].round(4).to_string())
    print(f"[PASS] All ten saved screens reconciled. Metric passes: {table.metric_pass.sum()}.")
    print("Omission is descriptive only. No changes to selection or submissions.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "artifacts/metrics")
