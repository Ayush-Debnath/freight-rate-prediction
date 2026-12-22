"""Paired descriptive checks on FR-009 predictions. No model fitting."""

from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ["EN", "RPM_OLS", "B_market", "A_no_market", "V2"]
PAIRS = [
    ("EN", "B_market"),
    ("EN", "V2"),
    ("B_market", "V2"),
    ("RPM_OLS", "A_no_market"),
]
PERIODS = ["Mar-Apr", "May-Jun", "Jul-Aug", "Sep-Oct"]


def validate(data, metrics):
    dates = pd.date_range("2025-03-01", "2025-10-31")
    if (
        len(data) != 38745
        or data.load_id.isna().any()
        or not data.load_id.is_unique
        or data.date.isna().any()
        or not pd.DatetimeIndex(data.date.unique()).sort_values().equals(dates)
    ):
        raise ValueError("Unexpected shipment or date coverage.")
    expected = np.array(PERIODS)[(data.date.dt.month.to_numpy() - 3) // 2]
    np.testing.assert_array_equal(data.period.to_numpy(), expected)
    prices = data[[*MODELS, "actual"]].to_numpy(dtype=float)
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Invalid dollar amounts.")
    np.testing.assert_allclose(data.V2, np.sqrt(data.A_no_market * data.B_market))
    errors = data[MODELS].sub(data.actual, axis=0).abs()
    reference = metrics.set_index(["period", "model"], verify_integrity=True)
    for period, n in zip(PERIODS, [9855, 9696, 9671, 9523], strict=True):
        block = errors[data.period == period]
        if len(block) != n:
            raise ValueError(f"Wrong row count for {period}")
        target = reference.loc[period].loc[MODELS]
        np.testing.assert_array_equal(target.n, np.full(len(MODELS), n))
        np.testing.assert_allclose(block.mean(), target.mae, rtol=0, atol=1e-7)
    return errors


def compare(data, metrics):
    errors = validate(data, metrics)
    gain = pd.DataFrame({f"{b} vs {a}": errors[a] - errors[b] for a, b in PAIRS})
    # The 245-day span gives 35 complete Saturday-Friday weeks.
    start = data.date.min()
    week = start + pd.to_timedelta(((data.date - start).dt.days // 7) * 7, unit="D")
    monthly = gain.groupby(data.date.dt.strftime("%Y-%m")).mean()
    weekly = gain.groupby(week).mean()
    totals = gain.groupby(week).sum()
    counts = gain.groupby(week).size()
    if len(weekly) != 35:
        raise ValueError("Expected 35 complete weeks.")
    omitted = (gain.sum() - totals).div(len(data) - counts, axis=0)
    summary = pd.DataFrame(
        {
            "gain_usd": gain.mean(),
            "loads_won_pct": 100 * gain.gt(0).mean(),
            "weeks_won": weekly.gt(0).sum(),
            "months_won": monthly.gt(0).sum(),
            "omit_week_min": omitted.min(),
            "omit_week_max": omitted.max(),
        }
    )
    weekly.index.name = "week_start"
    monthly.index.name = "month"
    return {"summary": summary, "monthly": monthly, "weekly": weekly}


def main():
    folder = Path(__file__).resolve().parents[1] / "artifacts" / "metrics"
    data = pd.read_csv(folder / "fr009_replay_predictions.csv", parse_dates=["date"])
    metrics = pd.read_csv(folder / "fr009_replay_metrics.csv")
    tables = compare(data, metrics)
    print("Positive USD gain favors the first model named in each comparison.")
    print("35 Saturday-Friday weeks. Omit-week columns drop one week at a time.")
    for name, table in tables.items():
        table.to_csv(folder / f"fr009_paired_{name}.csv")
        if name != "weekly":
            print(table.round(4).to_string())
    print("Exploratory historical comparison. No models or submission files changed.")


if __name__ == "__main__":
    main()
