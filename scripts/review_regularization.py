"""FR-010. Reconcile FR-006 linear sensitivity on March-August development folds."""

from pathlib import Path

import numpy as np
import pandas as pd

SETS = ("F10", "F08", "F05")
SETTINGS = (
    "OLS",
    "Ridge-0.1",
    "Ridge-1",
    "Ridge-10",
    "Ridge-100",
    *(f"EN-{a}-{r}" for a in ("0.001", "0.01", "0.1") for r in ("0.5", "0.95")),
)
COUNTS = {"Fold 1": 9855, "Fold 2": 9696, "Fold 3": 9671}
SELECTED = "F10/EN-0.001-0.95"


def losses(rows):
    names = [f"{group}/{setting}" for group in SETS for setting in SETTINGS]
    if rows.isna().any().any() or set(rows.model) != set(names):
        raise ValueError("Expected complete predictions for the 33 FR-006 linear configurations.")
    if len(rows) != 29222 * len(names) or rows.duplicated(["load_id", "model"]).any():
        raise ValueError("Invalid prediction count or duplicate shipment/model pair.")
    ref = rows.loc[rows.model == SELECTED].set_index("load_id", verify_integrity=True)
    if len(ref) != 29222 or ref.fold.value_counts().to_dict() != COUNTS:
        raise ValueError("Unexpected evaluation coverage.")
    calendar = pd.date_range("2025-03-01", "2025-08-31")
    if not pd.DatetimeIndex(ref.date.unique()).sort_values().equals(calendar):
        raise ValueError("Expected March-August 2025 only.")
    expected = "Fold " + ((ref.date.dt.month - 1) // 2).astype(str)
    if not expected.eq(ref.fold).all():
        raise ValueError("Fold and date disagree.")
    values = rows[["posted_rate", "predicted_rate"]].to_numpy()
    if not np.isfinite(values).all() or (rows.posted_rate <= 0).any():
        raise ValueError("Invalid prices.")
    for field in ("date", "fold", "posted_rate"):
        if not rows.load_id.map(ref[field]).eq(rows[field]).all():
            raise ValueError(f"Shipment mismatch in {field}.")
    pred = rows.pivot(index="load_id", columns="model", values="predicted_rate").loc[
        ref.index, names
    ]
    if pred.isna().any().any():
        raise ValueError("Missing model/ID pairs.")
    return ref, pred, pred.sub(ref.posted_rate, axis=0).abs()


def review(rows, folds, board):
    ref, pred, ae = losses(rows)
    fold_mae = ae.groupby(ref.fold).mean()
    historical = folds.pivot(index="fold", columns="model", values="eval_mae")
    if historical.shape != fold_mae.shape or len(board) != len(ae.columns):
        raise ValueError("Incomplete reference tables.")
    np.testing.assert_allclose(
        fold_mae, historical.loc[fold_mae.index, ae.columns], atol=1e-7, rtol=0
    )
    original = board.set_index("model", verify_integrity=True).loc[ae.columns]
    np.testing.assert_allclose(ae.mean(), original.mae, atol=1e-7, rtol=0)
    np.testing.assert_array_equal(original.n, np.full(len(original), len(ae)))
    results = []
    for group in SETS:
        baseline = ae[f"{group}/OLS"]
        for setting in SETTINGS:
            key = f"{group}/{setting}"
            gain = baseline - ae[key]
            by_fold = gain.groupby(ref.fold).mean()
            results.append(
                {
                    "model": key,
                    "mae": ae[key].mean(),
                    "gain_vs_ols": gain.mean(),
                    "worst_mae": fold_mae[key].max(),
                    "fold_wins": int((by_fold > 0).sum()),
                    "month_wins": int((gain.groupby(ref.date.dt.month).mean() > 0).sum()),
                    **by_fold.to_dict(),
                }
            )
    detail = pd.DataFrame(results).set_index("model")
    # Compare the selected EN directly with nearby alternatives on matched rows.
    comparisons = []
    for setting in ("OLS", "Ridge-0.1", "Ridge-1", "EN-0.001-0.5", "EN-0.01-0.95"):
        key = f"F10/{setting}"
        gain = ae[key] - ae[SELECTED]
        monthly = gain.groupby(ref.date.dt.month).agg(["sum", "size"])
        omitted = (gain.sum() - monthly["sum"]) / (len(gain) - monthly["size"])
        changes = (pred[key] - pred[SELECTED]).abs()
        comparisons.append(
            {
                "alternative": key,
                "en_gain": gain.mean(),
                "en_wins_pct": 100 * gain.gt(0).mean(),
                "median_price_change": changes.median(),
                "p95_price_change": changes.quantile(0.95),
                "omit_month_min": omitted.min(),
                "omit_month_max": omitted.max(),
            }
        )
    return detail, pd.DataFrame(comparisons).set_index("alternative")


def main():
    folder = Path(__file__).resolve().parents[1] / "artifacts" / "metrics"
    rows = pd.read_csv(
        folder / "fr006_linear_predictions.csv",
        parse_dates=["date"],
        usecols=["model", "load_id", "posted_rate", "predicted_rate", "date", "fold"],
    )
    detail, pairs = review(
        rows,
        pd.read_csv(folder / "fr006_linear_folds.csv"),
        pd.read_csv(folder / "fr006_linear_leaderboard.csv"),
    )
    print("Development only. Positive gains mean lower MAE in USD per shipment.")
    print(detail.loc[detail.index.str.startswith("F10/")].round(5).to_string())
    print("Positive en_gain favors the frozen F10 Elastic Net. Omit one month at a time.")
    print(pairs.round(5).to_string())
    detail.to_csv(folder / "fr010_regularization.csv")
    pairs.to_csv(folder / "fr010_en_pairs.csv")
    print("Verified 33 configurations on 29,222 matched shipments each. No refitting.")


if __name__ == "__main__":
    main()
