"""FR-011. Test equipment-specific slopes on the original F10 market term."""

from pathlib import Path

import numpy as np
from evaluate_distance import compare, report


def market_interactions(frame):
    """Dry Van retains the shared slope. Create both adjustments before scaling."""
    required = {"market_miles", "Flatbed", "Reefer"}
    additions = {"Flatbed_market_miles", "Reefer_market_miles"}
    if (
        frame.shape[1] != 20
        or not frame.columns.is_unique
        or not required.issubset(frame.columns)
        or additions.intersection(frame.columns)
    ):
        raise ValueError("Expected the original F10 features.")
    flags = frame[["Flatbed", "Reefer"]]
    if not flags.isin([0, 1]).all().all() or (flags.sum(axis=1) > 1).any():
        raise ValueError("Expected mutually exclusive binary equipment flags.")
    market = frame["market_miles"]
    if not np.isfinite(market.to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Invalid market interaction input.")
    return frame.assign(
        Flatbed_market_miles=market * frame["Flatbed"],
        Reefer_market_miles=market * frame["Reefer"],
    )


def run(dev, root):
    name = "EN_equipment"
    frame = compare(dev, root, market_interactions, name)
    equipment = dev.set_index("load_id", verify_integrity=True).loc[frame.index, "equipment"]
    if set(equipment) != {"Dry Van", "Flatbed", "Reefer"} or equipment.isna().any():
        raise ValueError("Unexpected equipment coverage.")
    errors = frame[["EN", "LPD", name]].sub(frame.actual, axis=0).abs()
    groups = errors.groupby(equipment, observed=True)
    table = groups.mean()
    table.insert(0, "n", groups.size())
    table["gain_vs_EN"] = table.EN - table[name]
    table["gain_vs_LPD"] = table.LPD - table[name]
    np.testing.assert_allclose(
        np.average(table[name], weights=table.n), errors[name].mean(), atol=1e-8, rtol=0
    )
    report(frame, root, "interactions")
    table.to_csv(root / "artifacts/metrics/fr011_interactions_equipment.csv")
    print("Equipment MAE in USD. Positive gains favor the challenger. Descriptive only.")
    print(table.round(4).to_string())


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
