"""Exploratory two-month model choices using completed replay blocks only."""

from pathlib import Path

import numpy as np
import pandas as pd
from compare_replay import PERIODS, validate

CANDIDATES = ["B_market", "V2", "A_no_market"]


def choose(history):
    """Lowest shipment-weighted MAE. Exact ties follow CANDIDATES order."""
    if history.empty:
        raise ValueError("Need at least one completed evaluation block.")
    losses = history[CANDIDATES].sub(history.actual, axis=0).abs()
    return losses.mean().idxmin()


def simulate(frame):
    decisions = []
    outputs = []
    for i, current in enumerate(PERIODS[1:], start=1):
        previous = PERIODS[i - 1]
        past = frame.loc[frame.period.isin(PERIODS[:i])]
        recent = past.loc[past.period == previous]
        test = frame.loc[frame.period == current]
        if past.date.max() >= test.date.min():
            raise ValueError("Decision and evaluation dates overlap.")
        last = choose(recent)
        cumulative = choose(past)
        out = test[["load_id", "period", "actual", "EN", *CANDIDATES]].copy()
        out["previous_block"] = test[last]
        out["all_previous"] = test[cumulative]
        outputs.append(out)
        decisions.append(
            {
                "evaluate": current,
                "latest_labels": past.date.max().date(),
                "previous_block": last,
                "all_previous": cumulative,
                "n": len(test),
            }
        )
    return pd.DataFrame(decisions), pd.concat(outputs, ignore_index=True)


def measure(output):
    names = ["EN", *CANDIDATES, "previous_block", "all_previous"]
    error = output[names].sub(output.actual, axis=0)
    absolute = error.abs()
    table = absolute.groupby(output.period).mean().loc[PERIODS[1:]].T
    table["pooled_mae"] = absolute.mean()
    table["bias"] = error.mean()
    table["rmse"] = np.sqrt(error.pow(2).mean())
    table["gain_vs_B"] = absolute.B_market.mean() - absolute.mean()
    return table


def main():
    directory = Path(__file__).resolve().parents[1] / "artifacts" / "metrics"
    data = pd.read_csv(directory / "fr009_replay_predictions.csv", parse_dates=["date"])
    metrics = pd.read_csv(directory / "fr009_replay_metrics.csv")
    validate(data, metrics)
    decisions, output = simulate(data)
    if len(output) != 28890 or not output.load_id.is_unique:
        raise ValueError("Unexpected May-October coverage.")
    for row in decisions.itertuples():
        # Even extreme changes to current and later labels cannot change this choice.
        changed = data.copy()
        changed.loc[changed.date > pd.Timestamp(row.latest_labels), "actual"] = 1.0
        other, _ = simulate(changed)
        cols = ["previous_block", "all_previous"]
        mask = decisions.evaluate == row.evaluate
        pd.testing.assert_frame_equal(decisions.loc[mask, cols], other.loc[mask, cols])
    summary = measure(output)
    print("March-April initializes both rules. Scores cover May-October only.")
    print(decisions.to_string(index=False))
    print(summary.round(4).to_string())
    print("Positive gain_vs_B means lower MAE than B_market.")
    print("Hypothetical Nov-Dec choices assuming labels through October 31:")
    print("Previous block:", choose(data.loc[data.period == PERIODS[-1]]))
    print("All previous:", choose(data))
    print("Verified label isolation for three historical decisions.")
    print("Exploratory only. No fitting or submission changes.")
    decisions.to_csv(directory / "fr009_choice_decisions.csv", index=False)
    summary.to_csv(directory / "fr009_choice_metrics.csv", index_label="model")


if __name__ == "__main__":
    main()
