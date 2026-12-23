"""Compare saved model families within each feature/target track on development folds."""

from pathlib import Path

import numpy as np
import pandas as pd

TRACKS = {"F10/price": "EN", "F05/rpm": "OLS"}
FAMILIES = {
    "trees": ("RF", "HGB-L1", "HGB-L2"),
    "boosting": ("XGB-L1", "XGB-L2", "LGB-L1", "LGB-L2"),
}
COUNTS = {"Fold 1": (9255, 9855), "Fold 2": (19110, 9696), "Fold 3": (28806, 9671)}


def aligned(rows):
    data = rows.set_index("load_id", verify_integrity=True).sort_index()
    dates = pd.to_datetime(data.date)
    if (
        len(data) != 29222
        or data.index.hasnans
        or not dates.between("2025-03-01", "2025-08-31").all()
        or not np.isfinite(data[["posted_rate", "predicted_rate"]]).all().all()
        or not data.posted_rate.gt(0).all()
    ):
        raise ValueError("Invalid development predictions.")
    for i, (fold, (_, n)) in enumerate(COUNTS.items()):
        mask = dates.dt.month.isin([3 + 2 * i, 4 + 2 * i])
        if mask.sum() != n or not data.fold[mask].eq(fold).all():
            raise ValueError("Invalid fold membership.")
    return data


def run(root):
    out = root / "artifacts/metrics"
    checks = pd.read_csv(out / "fr010_generalization_gaps.csv").set_index(
        ["model", "fold"], verify_integrity=True
    )
    records = []
    canonical = None
    references = {}
    for family, methods in FAMILIES.items():
        prefix = out / f"fr006_{family}"
        metrics = pd.read_csv(f"{prefix}_folds.csv").set_index(
            ["model", "fold"], verify_integrity=True
        )
        predictions = pd.read_csv(f"{prefix}_predictions.csv", dtype={"load_id": "string"})
        for track, base in TRACKS.items():
            baseline = f"{track}/{base}"
            for method in (base, *methods):
                name = f"{track}/{method}"
                data = aligned(predictions.loc[predictions.model.eq(name)])
                meta = data[["date", "fold", "posted_rate"]]
                if canonical is None:
                    canonical = meta
                pd.testing.assert_frame_equal(meta, canonical, check_exact=True)
                if method == base:
                    stored = references.setdefault(track, data.predicted_rate)
                    np.testing.assert_allclose(data.predicted_rate, stored, atol=1e-4, rtol=0)
                errors = (data.predicted_rate - data.posted_rate).abs()
                for fold, (nt, ne) in COUNTS.items():
                    row = metrics.loc[(name, fold)]
                    ref = metrics.loc[(baseline, fold)]
                    val = errors[data.fold.eq(fold)].mean()
                    if (
                        (row.train_n, row.eval_n) != (nt, ne)
                        or not np.isfinite(row.train_mae)
                        or row.train_mae < 0
                    ):
                        raise ValueError("Invalid training metrics.")
                    np.testing.assert_allclose(val, row.eval_mae, rtol=0, atol=1e-4)
                    if method == base:
                        key = "F10/price/EN-0.001-0.95" if base == "EN" else baseline
                        old = checks.loc[(key, fold)]
                        np.testing.assert_allclose(
                            [row.train_mae, val], [old.train_mae, old.eval_mae], rtol=0, atol=1e-4
                        )
                        if family == "boosting":
                            continue
                    records.append(
                        {
                            "track": track,
                            "method": method,
                            "fold": fold,
                            "eval_n": ne,
                            "train_mae": row.train_mae,
                            "eval_mae": val,
                            "gap": val - row.train_mae,
                            "train_gain": ref.train_mae - row.train_mae,
                            "eval_gain": ref.eval_mae - val,
                        }
                    )
    detail = pd.DataFrame(records)
    pooled = []
    for (track, method), g in detail.groupby(["track", "method"], sort=False):
        pooled.append(
            {
                "track": track,
                "method": method,
                "eval_mae": np.average(g.eval_mae, weights=g.eval_n),
                "eval_gain": np.average(g.eval_gain, weights=g.eval_n),
                "train_wins": int((g.train_gain > 1e-4).sum()),
                "eval_wins": int((g.eval_gain > 1e-4).sum()),
                "train_win_eval_loss": int(((g.train_gain > 1e-4) & (g.eval_gain < -1e-4)).sum()),
            }
        )
    summary = pd.DataFrame(pooled)
    detail.to_csv(out / "fr010_complexity_folds.csv", index=False)
    summary.to_csv(out / "fr010_complexity_summary.csv", index=False)
    print("Positive gains favor the alternative over EN or RPM OLS. Wins count folds out of 3.")
    print(summary.round(4).to_string(index=False))
    print("[PASS] 29,222 matched development shipments per model. No refitting.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1])
