"""FR-009: compare expanding vs trailing 90 days at five two-month origins."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from replay_v2 import component
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS


def prepare(dev):
    data = dev[["load_id", *INPUTS, "posted_rate"]].copy()
    data["date"] = pd.to_datetime(data.date)
    for col in set(data) - {"date", "load_id", "pickup", "delivery", "equipment"}:
        data[col] = data[col].astype(float)
    calendar = pd.date_range("2025-01-01", "2025-10-31")
    positive = data[["distance", "posted_rate"]].to_numpy()
    if (
        len(data) != 48000
        or data.load_id.isna().any()
        or not pd.DatetimeIndex(data.date.unique()).sort_values().equals(calendar)
        or not np.isfinite(positive).all()
        or (positive <= 0).any()
    ):
        raise ValueError("Invalid development coverage or values.")
    return data.set_index("load_id", verify_integrity=True)


def forecast(data, start):
    end = start + pd.DateOffset(months=2)
    train = data.loc[data.date < start]
    short = train.loc[train.date >= start - pd.Timedelta(days=90)]
    test = data.loc[(data.date >= start) & (data.date < end)]
    if short.date.nunique() != 90 or train.date.max() >= test.date.min():
        raise ValueError("Unexpected training dates.")
    print(f"{start:%Y-%m} | train {len(train)} vs {len(short)} | test {len(test)}", flush=True)
    out = test[["date", "posted_rate"]].rename(columns={"posted_rate": "actual"})
    out["origin"] = start.strftime("%Y-%m")
    out["lead"] = 1 + (test.date >= start + pd.DateOffset(months=1)).astype(int)
    for name, history in (("expanding", train), ("recent90", short)):
        values = component(history[INPUTS], test[INPUTS], history.posted_rate, True)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Invalid forecast.")
        out[name] = values
    return out


def measure(frame):
    errors = frame[["expanding", "recent90"]].sub(frame.actual, axis=0)
    mae = errors.abs().mean()
    return {
        "n": len(frame),
        "expanding_mae": mae["expanding"],
        "recent90_mae": mae["recent90"],
        "gain_usd": mae["expanding"] - mae["recent90"],
        "expanding_bias": errors["expanding"].mean(),
        "recent90_bias": errors["recent90"].mean(),
    }


def report(frames, reference, folder):
    primary = pd.concat(frames[::2], verify_integrity=True)
    alternate = pd.concat(frames[1::2], verify_integrity=True)
    if len(primary) != 28890 or not alternate.index.isin(primary.index).all():
        raise ValueError("Unexpected evaluation coverage.")
    for group in (primary, alternate):
        if group.origin.nunique() * 2 != group.date.dt.month.nunique():
            raise ValueError("Overlapping primary or alternate windows.")
    ref = reference.loc[primary.index]
    np.testing.assert_array_equal(ref.date.to_numpy(), primary.date.to_numpy())
    np.testing.assert_allclose(ref.actual, primary.actual, rtol=0, atol=1e-8)
    np.testing.assert_allclose(ref.B_market, primary["expanding"], rtol=0, atol=1e-5)
    rows = {block.origin.iloc[0]: measure(block) for block in frames}
    rows["Primary May-Oct"] = measure(primary)
    rows["Alternate Jun-Sep"] = measure(alternate)
    for lead in (1, 2):
        rows[f"Primary month {lead}"] = measure(primary.loc[primary.lead == lead])
    summary = pd.DataFrame.from_dict(rows, orient="index")
    print("Positive gain favors 90 days. Both models use a 30-day half-life.")
    print(summary.round(4).to_string())
    print("May, July and September starts form the primary pool of 28,890 loads.")
    print("June and August starts reuse shipments. Never pool all five starts.")
    print("Exploratory only. Same-day market inputs required.")
    folder.mkdir(parents=True, exist_ok=True)
    summary.to_csv(folder / "fr009_window_summary.csv", index_label="evaluation")
    pd.concat(frames).reset_index().set_index(["origin", "load_id"], verify_integrity=True).to_csv(
        folder / "fr009_window_predictions.csv"
    )


def run(dev, root):
    folder = root / "artifacts" / "metrics"
    ref = pd.read_csv(
        folder / "fr009_replay_predictions.csv",
        parse_dates=["date"],
        usecols=["load_id", "date", "actual", "B_market"],
    ).set_index("load_id", verify_integrity=True)
    data = prepare(dev)
    starts = pd.date_range("2025-05-01", "2025-09-01", freq="MS")
    report([forecast(data, start) for start in starts], ref, folder)


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    with warnings.catch_warnings(), threadpool_limits(limits=1, user_api="blas"):
        warnings.simplefilter("error", ConvergenceWarning)
        run(load_datasets(load_config(project)).development, project)
