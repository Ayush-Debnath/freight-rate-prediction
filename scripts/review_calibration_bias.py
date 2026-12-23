"""FR-011 residual diagnostics using saved development predictions only."""

from pathlib import Path

import numpy as np
import pandas as pd

BLOCKS = {"Mar-Apr": 9855, "May-Jun": 9696, "Jul-Aug": 9671}
SOURCES = {"EN": ("replay", "EN"), "LPD": ("components", "level_plus_departure")}


def load_reference(folder, source, column):
    path = folder / f"fr009_{source}_predictions.csv"
    # Select by period before numeric conversion. Never compute September-October scores.
    data = pd.read_csv(path, usecols=["load_id", "date", "period", "actual", column], dtype=str)
    data = data.loc[data.period.isin(BLOCKS)].copy()
    data["date"] = pd.to_datetime(data.date, errors="raise")
    if (
        data.isna().any().any()
        or data.load_id.str.strip().eq("").any()
        or data.period.value_counts().to_dict() != BLOCKS
    ):
        raise ValueError("Incomplete development records.")
    data = data.set_index("load_id", verify_integrity=True).sort_index()
    data[["actual", column]] = data[["actual", column]].astype(float)
    prices = data[["actual", column]].to_numpy()
    if not np.isfinite(prices).all() or (prices <= 0).any():
        raise ValueError("Expected positive finite prices.")
    scores = pd.read_csv(folder / f"fr009_{source}_metrics.csv").set_index(
        ["period", "model"], verify_integrity=True
    )
    for month, period in zip((3, 5, 7), BLOCKS, strict=True):
        part = data.loc[data.period.eq(period)]
        start = pd.Timestamp(2025, month, 1)
        days = pd.date_range(start, start + pd.DateOffset(months=2), inclusive="left")
        if not pd.DatetimeIndex(part.date.unique()).sort_values().equals(days):
            raise ValueError(f"Wrong development calendar for {period}")
        baseline = scores.loc[(period, column)]
        if baseline.n != len(part):
            raise ValueError("Reference count mismatch.")
        np.testing.assert_allclose(
            (part[column] - part.actual).abs().mean(),
            baseline.mae,
            rtol=0,
            atol=1e-7,
            err_msg=f"{period} {column}",
        )
    return data


def aligned(folder):
    en = load_reference(folder, *SOURCES["EN"])
    other = load_reference(folder, *SOURCES["LPD"])
    meta = ["date", "period", "actual"]
    pd.testing.assert_frame_equal(en[meta], other[meta], check_exact=True)
    return en.assign(LPD=other.level_plus_departure)


def profile(errors):
    """Use the full shipment count as denominator for both signed contributions."""
    e = np.asarray(errors, dtype=float)
    if e.ndim != 1 or not e.size or not np.isfinite(e).all():
        raise ValueError("Expected finite signed errors.")
    n = len(e)
    k = (n + 99) // 100
    order = np.argsort(-np.abs(e), kind="stable")
    tail = e[order[:k]]
    rest = e[order[k:]]
    result = {
        "n": n,
        "mae": np.abs(e).mean(),
        "bias": e.mean(),
        "median_error": np.median(e),
        "under_pct": 100 * (e < 0).mean(),
        "over_pct": 100 * (e > 0).mean(),
        "equal_pct": 100 * (e == 0).mean(),
        "tail_n": k,
        "tail_mae": np.abs(tail).sum() / n,
        "tail_bias": tail.sum() / n,
        "rest_bias": rest.sum() / n,
    }
    np.testing.assert_allclose(
        result["bias"], result["tail_bias"] + result["rest_bias"], rtol=0, atol=1e-9
    )
    return result


def run(folder):
    data = aligned(folder)
    comparison = data.loc[data.period.ne("Mar-Apr")]
    if len(comparison) != 19367:
        raise ValueError("Unexpected comparison coverage.")
    groups = {p: data.loc[data.period.eq(p)] for p in BLOCKS}
    groups["May-Aug"] = comparison
    monthly = dict(list(data.groupby(data.date.dt.strftime("%Y-%m"))))
    for name, windows in (("blocks", groups), ("monthly", monthly)):
        rows = []
        for key in SOURCES:
            for period, part in windows.items():
                rows.append({"model": key, "period": period, **profile(part[key] - part.actual)})
        report = pd.DataFrame(rows).set_index(["model", "period"])
        report.to_csv(folder / f"fr011_bias_{name}.csv")
        print(
            report[
                [
                    "n",
                    "mae",
                    "bias",
                    "median_error",
                    "under_pct",
                    "tail_mae",
                    "tail_bias",
                    "rest_bias",
                ]
            ]
            .round(4)
            .to_string()
        )
    print("Error = predicted minus posted USD. Tail = largest 1% by absolute error, rounded up.")
    print("[PASS] Both saved references reconciled on 29,222 loads. May-Aug comparison: 19,367.")
    print("No refitting, calibration, holdout scoring or submission writes.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "artifacts/metrics")
