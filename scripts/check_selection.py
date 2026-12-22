"""Check the FR-007 decisions against the FR-006 shortlist without loading shipments."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TRACKS = {
    "validation": {"F10/price/EN-0.001-0.95", "F10/price/OLS", "F08/price/Ridge-1"},
    "december": {"F05/rpm/OLS", "F05/price/OLS", "F05/rpm/XGB-L2"},
}


def check_selection(config, table):
    if config["version"] != 1 or config["benchmark_commit"] != "66c29db":
        raise ValueError("Unexpected protocol version or benchmark revision.")
    order = [config["selection_metric"], *config["tie_breakers"]]
    if order != ["mae", "worst_mae", "model"] or config["evaluation_rows"] != 29222:
        raise ValueError("Unexpected ranking rule or development coverage.")
    expected = {
        "train_end": "2025-08-31",
        "train_rows": 38477,
        "start": "2025-09-01",
        "end": "2025-10-31",
        "rows": 9523,
        "policy": "report_only",
    }
    if config["holdout"] != expected:
        raise ValueError("Unexpected holdout plan.")
    if set(config["tracks"]) != set(TRACKS):
        raise ValueError("Expected validation and December tracks.")
    if not table.model.is_unique or set(table.model) != set.union(*TRACKS.values()):
        raise ValueError("Expected six distinct FR-006 candidates.")
    folds = ["Fold 1", "Fold 2", "Fold 3"]
    scores = table[["mae", "worst_mae", *folds]].to_numpy(dtype=float)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("MAE values must be finite and nonnegative.")
    if not table.n.eq(29222).all() or not table.nonpositive_predictions.eq(0).all():
        raise ValueError("Check candidate coverage and prediction validity.")
    np.testing.assert_allclose(table[folds].max(axis=1), table.worst_mae, rtol=0, atol=1e-6)
    pooled = table[folds].to_numpy() @ np.array([9855, 9696, 9671]) / 29222
    np.testing.assert_allclose(pooled, table.mae, rtol=0, atol=1e-6)
    winners = {}
    for name, allowed in TRACKS.items():
        track = config["tracks"][name]
        ids = [track["primary"], *track["comparisons"]]
        if len(ids) != 3 or set(ids) != allowed:
            raise ValueError(f"Invalid candidate list for {name}.")
        market = name == "validation"
        subset = table.loc[table.model.isin(ids)].sort_values(order)
        if track["market"] is not market or not subset.market.eq(market).all():
            raise ValueError(f"Incorrect market availability for {name}.")
        best = subset.iloc[0]
        if best.model != track["primary"]:
            raise ValueError(f"Primary disagrees with development ranking for {name}.")
        winners[name] = (best.model, float(best.mae))
    return winners


def main():
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "configs/model_selection.yaml").read_text(encoding="utf-8"))
    table = pd.read_csv(root / "artifacts/metrics/fr006_shortlist.csv")
    for name, (model, mae) in check_selection(config, table).items():
        print(f"[PASS] {name} | {model} | pooled MAE USD {mae:.4f}")
    print("[PASS] Six candidates verified. No shipment or holdout files read.")


if __name__ == "__main__":
    main()
