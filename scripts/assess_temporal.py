"""FR-009 final historical comparison. Reads existing evaluation predictions only."""

from pathlib import Path

import numpy as np
import pandas as pd
from check_temporal_choice import simulate
from compare_replay import MODELS, validate

EXTRA = ["none120", "none30", "daily120", "daily_equal"]
PARTS = ["departure_only", "level_plus_departure"]


def aligned(rows, reference):
    x = rows.set_index("load_id", verify_integrity=True)
    if len(x) != len(reference) or not reference.index.isin(x.index).all():
        raise ValueError("Shipment coverage mismatch.")
    x = x.loc[reference.index]
    np.testing.assert_array_equal(x.date.to_numpy(), reference.date.to_numpy())
    np.testing.assert_allclose(x.actual, reference.actual, rtol=0, atol=1e-8)
    return x


def check_prices(frame):
    values = frame.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Invalid prices.")


def windows(data, reference):
    check_prices(data[["expanding", "recent90", "actual"]])
    origins = pd.date_range("2025-05-01", "2025-09-01", freq="MS")
    if set(data.origin) != set(origins.strftime("%Y-%m")) or data.origin.isna().any():
        raise ValueError("Unexpected origins.")
    primary, pairs = [], []
    for i, start in enumerate(origins):
        expected = reference.loc[
            (reference.date >= start) & (reference.date < start + pd.DateOffset(months=2))
        ]
        block = aligned(data.loc[data.origin == start.strftime("%Y-%m")], expected)
        lead = 1 + (block.date >= start + pd.DateOffset(months=1)).astype(int)
        np.testing.assert_array_equal(block.lead, lead)
        if i % 2 == 0:
            np.testing.assert_allclose(block["expanding"], expected.B_market, rtol=0, atol=1e-5)
            primary.append(block.recent90)
        pairs.append(block.reset_index())
    all_rows = pd.concat(pairs, ignore_index=True)
    shared = reference.loc[reference.date.dt.month.between(6, 9)]
    if len(shared) != 19124:
        raise ValueError("Expected 19,124 matched loads.")
    overlap = all_rows.loc[all_rows.date.dt.month.between(6, 9)]
    leads = [aligned(overlap.loc[overlap.lead == k], shared) for k in (1, 2)]
    rows = []
    for name in ("expanding", "recent90"):
        err = pd.DataFrame(
            {k: (block[name] - shared.actual).abs() for k, block in enumerate(leads, 1)}
        )
        groups = list(err.groupby(shared.date.dt.strftime("%Y-%m")))
        groups.append(("Jun-Sep", err))
        for month, group in groups:
            rows.append(
                {
                    "model": name,
                    "month": month,
                    "n": len(group),
                    "mae_1": group[1].mean(),
                    "mae_2": group[2].mean(),
                    "extra_mae_2": (group[2] - group[1]).mean(),
                }
            )
    return pd.concat(primary, verify_integrity=True), pd.DataFrame(rows)


def compare(frame, names):
    check_prices(frame[names])
    err = frame[names].sub(frame.actual, axis=0)
    ae = err.abs()
    monthly = ae.groupby(frame.date.dt.strftime("%Y-%m")).mean()
    by_block = ae.groupby(frame.period).mean()
    return pd.DataFrame(
        {
            "n": len(frame),
            "mae": ae.mean(),
            "bias": err.mean(),
            "rmse": np.sqrt(err.pow(2).mean()),
            "worst_block": by_block.max(),
            "gain_vs_B": ae.B_market.mean() - ae.mean(),
            "months_beating_B": monthly.lt(monthly.B_market, axis=0).sum(),
        }
    ).sort_values("mae")


def run(folder):
    def read(label):
        return pd.read_csv(folder / f"fr009_{label}_predictions.csv", parse_dates=["date"])

    replay = read("replay")
    validate(replay, pd.read_csv(folder / "fr009_replay_metrics.csv"))
    _, choices = simulate(replay)
    base = replay.set_index("load_id", verify_integrity=True)
    for source, cols in (("controls", EXTRA), ("components", PARTS)):
        x = aligned(read(source), base)
        np.testing.assert_allclose(x.B_market, base.B_market, rtol=0, atol=1e-5)
        base[cols] = x[cols]
    recent, paired = windows(read("window"), base)
    fixed = MODELS + EXTRA + PARTS
    later = base.loc[base.date.dt.month >= 5].copy()
    policies = ["previous_block", "all_previous"]
    later[policies] = choices.set_index("load_id", verify_integrity=True)[policies]
    later["recent90"] = recent
    if len(later) != 28890:
        raise ValueError("Unexpected May-October coverage.")
    tables = {
        "Mar-Oct": compare(base, fixed),
        "May-Oct": compare(later, fixed + policies + ["recent90"]),
    }
    for label, table in tables.items():
        print(label, "| positive gain favors the listed method over B_market")
        print(table.round(4).to_string())
    print("Matched shipments | positive extra_mae_2 means larger second-month error")
    print(paired.round(4).to_string(index=False))
    pd.concat(tables, names=["coverage", "method"]).to_csv(folder / "fr009_assessment.csv")
    paired.to_csv(folder / "fr009_matched_horizons.csv", index=False)
    print("Exploratory only. No fitting, model selection or submission changes.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "artifacts" / "metrics")
