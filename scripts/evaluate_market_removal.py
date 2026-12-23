"""FR-011. Remove market_miles from F10 before scaling and refit price Elastic Net."""

from pathlib import Path

from evaluate_distance import compare, report


def remove_market(features):
    """Keep the 19 non-market columns in their original order."""
    market = [name for name in features.columns if "market" in name.lower()]
    if features.shape[1] != 20 or not features.columns.is_unique or market != ["market_miles"]:
        raise ValueError(
            "Expected 20 unique F10 columns with market_miles as the only market term."
        )
    return features.drop(columns="market_miles")


def run(dev, root):
    frame = compare(dev, root, remove_market, "EN_no_market")
    report(frame, root, "market_removal")
    for period, rows in frame.groupby("period", sort=False):
        gain = (rows.EN - rows.actual).abs() - (rows.EN_no_market - rows.actual).abs()
        print(f"{period} | MAE gain from removing market_miles vs EN: USD {gain.mean():+.4f}")
    print("Positive gain favors removal. Both fits keep the price target and EN settings.")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
