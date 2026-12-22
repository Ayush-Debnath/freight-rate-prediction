"""Verify the frozen prediction plan and reconcile the aggregate drift evidence."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from check_selection import check_selection

from freight_rate.experiments import INPUTS
from freight_rate.model_registry import CANDIDATES, DESIGNS

EXPECTED = {"validation": "F10/price/EN-0.001-0.95", "december": "F05/rpm/OLS"}


def check(root):
    metrics = root / "artifacts/metrics"
    config = yaml.safe_load((root / "configs/model_selection.yaml").read_text(encoding="utf-8"))
    winners = check_selection(config, pd.read_csv(metrics / "fr006_shortlist.csv"))
    if {key: value[0] for key, value in winners.items()} != EXPECTED:
        raise ValueError("Unexpected primary assignment.")
    if set(INPUTS) & {"quote_signal", "load_id", "posted_rate", "predicted_rate"}:
        raise ValueError("Forbidden model input.")
    for name, design in [
        (EXPECTED["validation"], ("none", "interaction", 20)),
        (EXPECTED["december"], ("cyclic", "none", 21)),
    ]:
        if name not in CANDIDATES or DESIGNS[name.split("/")[0]] != design:
            raise ValueError(f"Unexpected feature design for {name}.")

    def read(suffix, keys):
        return pd.read_csv(metrics / f"fr008_drift_{suffix}.csv").set_index(
            keys, verify_integrity=True
        )

    overview = read("overview", "period")
    numeric = read("numeric", ["reference", "period", "field"])
    coverage = read("coverage", ["reference", "period"])
    sizes = {
        "Jan-Oct": 48000,
        "Jan-Aug": 38477,
        "Sep-Oct": 9523,
        "Nov-Dec": 12000,
        "Nov": 5836,
        "Dec": 6164,
    }
    if overview.rows.to_dict() != sizes:
        raise ValueError("Unexpected period coverage.")
    pairs = pd.MultiIndex.from_product(
        [["Jan-Oct", "Jan-Aug", "Sep-Oct"], ["Nov-Dec", "Nov", "Dec"]]
    )
    fields = ["distance", "weight", "market_index"]
    expected = {(a, b, c) for a, b in pairs for c in fields}
    if set(coverage.index) != set(pairs) or set(numeric.index) != expected:
        raise ValueError("Incomplete reference and validation pairs.")
    for (ref, period, field), row in numeric.iterrows():
        if (
            row.rows != sizes[period]
            or row.valid + row.missing + row.nonpositive != row.rows
            or not 0 <= row.ks_distance <= 1
        ):
            raise ValueError(f"Invalid drift statistics for {ref}, {period}, {field}.")
        if field == "market_index":
            np.testing.assert_allclose(
                [row["median"], row.reference_median, 100 * row.missing / row.rows],
                [
                    overview.at[period, "market_median"],
                    overview.at[ref, "market_median"],
                    overview.at[period, "missing_pct"],
                ],
                atol=1e-7,
            )
    full = coverage.loc[("Jan-Oct", "Nov-Dec")]
    if full.invalid_coord_rows or full.unseen_equipment_rows:
        raise ValueError("Review invalid coordinates or unseen equipment before fitting.")
    for track, name in EXPECTED.items():
        print(f"[PASS] {track} | {name}")
    for ref in ("Jan-Aug", "Jan-Oct", "Sep-Oct"):
        row = numeric.loc[(ref, "Nov-Dec", "market_index")]
        print(f"{ref} vs Nov-Dec | market KS {row.ks_distance:.4f} | missing {int(row.missing)}")
    print(
        f"New cities {full.new_cities} | affected loads {full.new_city_rows} | unseen lane rows {full.unseen_lane_rows}"
    )
    print("[PASS] Aggregate inputs reconciled. No model training or predictions.")


if __name__ == "__main__":
    check(Path(__file__).resolve().parents[1])
