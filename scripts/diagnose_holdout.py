"""FR-007. Descriptive error analysis and one post-holdout F03 control fit."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS
from freight_rate.feature_pipeline import FreightFeatureTransformer
from freight_rate.model_registry import CANDIDATES
from freight_rate.splits import build_split_plan

EN = "F10/price/EN-0.001-0.95"
RPM = "F05/rpm/OLS"
OLS = "F10/price/OLS"


def load_frames(dev, root):
    split = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml").holdout
    data = dev.copy()
    data["load_id"] = data.load_id.astype("string")
    data["date"] = pd.to_datetime(data.date)
    data["rpm"] = data.posted_rate / data.distance
    train = data.iloc[split.train_idx].set_index("load_id", verify_integrity=True)
    test = data.iloc[split.eval_idx].set_index("load_id", verify_integrity=True).copy()
    if (
        len(train) != 38477
        or len(test) != 9523
        or train.date.max() != pd.Timestamp("2025-08-31")
        or set(test.date) != set(pd.date_range("2025-09-01", "2025-10-31"))
    ):
        raise ValueError("Unexpected holdout boundaries.")
    path = root / "artifacts/metrics"
    rows = pd.read_csv(
        path / "fr007_holdout_predictions.csv", dtype={"load_id": "string"}, parse_dates=["date"]
    )
    summary = pd.read_csv(path / "fr007_holdout_summary.csv").set_index(
        "model", verify_integrity=True
    )
    if (
        len(rows) != 57138
        or set(rows.model) != set(CANDIDATES)
        or set(summary.index) != set(CANDIDATES)
    ):
        raise ValueError("Incomplete holdout export.")
    for name, part in rows.groupby("model"):
        block = part.set_index("load_id", verify_integrity=True)
        if set(block.index) != set(test.index):
            raise ValueError(f"Shipment coverage changed for {name}")
        block = block.loc[test.index]
        if not block.date.eq(test.date).all() or not np.isfinite(block.predicted_rate).all():
            raise ValueError(f"Invalid dates or predictions for {name}")
        np.testing.assert_allclose(block.posted_rate, test.posted_rate, atol=1e-6, rtol=0)
        err = block.predicted_rate - test.posted_rate
        np.testing.assert_allclose(
            [err.abs().mean(), err.mean()],
            summary.loc[name, ["mae", "mean_bias"]].to_numpy(dtype=float),
            atol=1e-6,
            rtol=0,
        )
        test[name] = block.predicted_rate
    return train, test


def market_summary(train, test):
    rows = []
    for label, part in [
        ("Jan-Aug", train),
        ("Sep-Oct", test),
        ("Sep", test.loc[test.date.dt.month.eq(9)]),
        ("Oct", test.loc[test.date.dt.month.eq(10)]),
    ]:
        daily = part.groupby("date")[["market_index", "rpm"]].median().dropna()
        rows.append(
            {
                "period": label,
                "n": len(part),
                "days": len(daily),
                "missing": part.market_index.isna().sum(),
                "market_q25": part.market_index.quantile(0.25),
                "median_market": part.market_index.median(),
                "market_q75": part.market_index.quantile(0.75),
                "median_rpm": part.rpm.median(),
                "daily_corr": daily.market_index.corr(daily.rpm),
                "change_corr": daily.market_index.diff().corr(daily.rpm.diff()),
            }
        )
    return pd.DataFrame(rows)


def segments(train, test):
    en = test[EN] - test.posted_rate
    rpm = test[RPM] - test.posted_rate
    delta = en.abs() - rpm.abs()
    # Peer labels are descriptive and use earlier training data for the reference.
    cuts = [0, 250, 500, 1000, 1500, 2000, np.inf]
    labels = ["<250", "250-499", "500-999", "1000-1499", "1500-1999", "2000+"]

    def band(part):
        return pd.cut(part.distance, cuts, labels=labels, right=False)

    peers = train.groupby([train.equipment, band(train)], observed=True).rpm.median()
    typical = peers.reindex(pd.MultiIndex.from_arrays([test.equipment, band(test)])).to_numpy()
    if not np.isfinite(typical).all() or (typical <= 0).any():
        raise ValueError("Invalid historical peer median.")
    ratio = test.rpm / typical
    q = train.market_index.quantile([0.25, 0.5, 0.75]).tolist()
    bins = pd.cut(test.market_index, [-np.inf, *q, np.inf], labels=["Q1", "Q2", "Q3", "Q4"])
    groups = {
        "overall": pd.Series("All", index=test.index),
        "week_start": (test.date - pd.to_timedelta(test.date.dt.dayofweek, unit="D")).dt.strftime(
            "%Y-%m-%d"
        ),
        "equipment": test.equipment,
        "miles": band(test),
        "availability": test.market_index.isna().map({True: "Missing", False: "Available"}),
        "training_market_quartile": bins.cat.add_categories("Missing").fillna("Missing"),
        "peer_rpm": ratio.between(0.5, 2).map(
            {True: "Within factor two", False: "Outside factor two"}
        ),
    }
    rows = []
    for dimension, key in groups.items():
        for value, ids in test.groupby(key, observed=True).groups.items():
            rows.append(
                {
                    "dimension": dimension,
                    "segment": str(value),
                    "n": len(ids),
                    "days": test.loc[ids, "date"].nunique(),
                    "EN_mae": en.loc[ids].abs().mean(),
                    "RPM_mae": rpm.loc[ids].abs().mean(),
                    "EN_bias": en.loc[ids].mean(),
                    "RPM_bias": rpm.loc[ids].mean(),
                    "delta_usd": delta.loc[ids].mean(),
                    "gap_contribution": delta.loc[ids].sum() / len(test),
                }
            )
    out = pd.DataFrame(rows)
    if not out.groupby("dimension").n.sum().eq(len(test)).all():
        raise ValueError("Missing segment coverage.")
    np.testing.assert_allclose(
        out.groupby("dimension").gap_contribution.sum(), delta.mean(), atol=1e-8
    )
    return out


def market_control(train, test, metrics):
    # Exploratory comparison only. F03 and F10 price OLS differ by market_miles.
    pipe = make_pipeline(
        FreightFeatureTransformer(nonlinear=True, geography=True, calendar="none", market="none"),
        StandardScaler(),
        LinearRegression(),
    )
    with threadpool_limits(limits=1):
        pipe.fit(train[INPUTS], train.posted_rate)
        pred = pipe.predict(test[INPUTS])
    if len(pipe[0].get_feature_names_out()) != 19 or not np.isfinite(pred).all():
        raise ValueError("Invalid F03 control.")
    cv = pd.read_csv(metrics / "fr006_ablation_leaderboard.csv").set_index(
        "model", verify_integrity=True
    )
    rows = [
        {
            "period": "Mar-Aug CV",
            "n": int(cv.at["F03", "n"]),
            "F03_mae": cv.at["F03", "mae"],
            "F10_mae": cv.at["F10", "mae"],
            "F03_bias": cv.at["F03", "mean_bias"],
            "F10_bias": cv.at["F10", "mean_bias"],
        }
    ]
    base = pred - test.posted_rate
    market = test[OLS] - test.posted_rate
    for label, mask in [
        ("Sep-Oct", test.date.notna()),
        ("Sep", test.date.dt.month.eq(9)),
        ("Oct", test.date.dt.month.eq(10)),
    ]:
        rows.append(
            {
                "period": label,
                "n": mask.sum(),
                "F03_mae": base[mask].abs().mean(),
                "F10_mae": market[mask].abs().mean(),
                "F03_bias": base[mask].mean(),
                "F10_bias": market[mask].mean(),
            }
        )
    out = pd.DataFrame(rows)
    out["market_gain_usd"] = out.F03_mae - out.F10_mae
    return out


def plot(train, test, table, folder):
    folder.mkdir(exist_ok=True, parents=True)
    fig = Figure(figsize=(12, 5), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax, col, label in [
        (left, "weekly", "Week starting Monday"),
        (right, "miles", "Distance (miles)"),
    ]:
        part = table.loc[table.dimension.eq("week_start" if col == "weekly" else col)]
        ticks = list(part.segment)
        if col == "weekly":
            ticks = [pd.Timestamp(t).strftime("%b %d") for t in ticks]
        values = part.delta_usd.to_numpy()
        bars = ax.bar(range(len(values)), values, color=np.where(values >= 0, "#086e76", "#bc5a20"))
        ax.bar_label(bars, fmt="%.1f", fontsize=8, padding=3)
        ax.set_xticks(range(len(values)), ticks, rotation=35, ha="right")
        ax.set_xlabel(label)
        ax.axhline(0, color="#455669", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(y=0.17)
    left.set_ylabel("Elastic Net MAE minus RPM OLS MAE (USD)")
    fig.suptitle("Holdout pricing error by week and distance", weight="bold", fontsize=16)
    fig.supxlabel(
        "Positive values favor F05 RPM OLS. The final week covers October 27–31 only.", fontsize=10
    )
    fig.savefig(folder / "30_holdout_segments.png", dpi=180)
    daily = pd.concat([train, test]).groupby("date")[["market_index", "rpm"]].median()
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    for ax, col, color, label in zip(
        axes,
        ["market_index", "rpm"],
        ["#145979", "#0d8677"],
        ["Market index", "Posted USD per mile"],
        strict=True,
    ):
        ax.plot(daily.index, daily[col], color=color, alpha=0.2, lw=1)
        ax.plot(daily.index, daily[col].rolling(7).mean(), color=color, lw=2)
        ax.axvspan(test.date.min(), test.date.max(), color="#ed9a36", alpha=0.14)
        ax.set_ylabel(label)
        ax.spines[["top", "right"]].set_visible(False)
        ax.margins(x=0)
    axes[1].set_xticks(
        pd.date_range("2025-01-01", "2025-10-01", freq="MS"),
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct"],
    )
    fig.suptitle("Market index and posted rates in 2025", weight="bold", fontsize=16)
    fig.supxlabel(
        "Thin lines show daily medians. Bold lines show trailing seven-day averages. Shading marks the holdout.",
        fontsize=10,
    )
    fig.savefig(folder / "31_holdout_market.png", dpi=180)


def run(dev, root):
    train, test = load_frames(dev, root)
    metrics = root / "artifacts" / "metrics"
    table = segments(train, test)
    control = market_control(train, test, metrics)
    for suffix, frame in [
        ("market", market_summary(train, test)),
        ("segments", table),
        ("control", control),
    ]:
        frame.to_csv(metrics / f"fr007_diagnostics_{suffix}.csv", index=False)
        print(frame.round(4).to_string(index=False))
    print("Positive delta_usd favors RPM OLS. Positive market_gain_usd favors including market.")
    print("Exploratory F03 comparison only. Frozen predictions and assignments unchanged.")
    plot(train, test, table, root / "artifacts" / "figures")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
