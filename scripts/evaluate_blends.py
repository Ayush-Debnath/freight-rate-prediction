"""FR-011. Evaluate only the two prespecified log-price blends of EN and LPD."""

from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_calibration import assess
from review_calibration_bias import aligned

WEIGHTS = {"EN_LPD25": 0.25, "EN_LPD50": 0.50}


def blend(prices):
    """Accept only unadjusted predictions. The suffix is the LPD percentage."""
    if list(prices.columns) != ["EN", "LPD"] or not prices.index.is_unique or prices.empty:
        raise ValueError("Expected unique shipment rows with only EN and LPD.")
    values = prices.to_numpy(dtype=float)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Both base forecasts must be finite and positive.")
    result = pd.DataFrame(index=prices.index)
    en, lpd = np.log(values).T
    for name, w in WEIGHTS.items():
        price = np.exp((1 - w) * en + w * lpd)
        if not np.isfinite(price).all() or (price <= 0).any():
            raise ValueError("Invalid geometric blend.")
        result[name] = price
    return result


def run(folder):
    data = aligned(folder)
    # Complete the reference diagnostics with median absolute error by month and block.
    groups = {
        **dict(list(data.groupby("period", sort=False))),
        **dict(list(data.groupby(data.date.dt.strftime("%Y-%m")))),
    }
    medians = pd.DataFrame(
        {
            key: part[["EN", "LPD"]].sub(part.actual, axis=0).abs().median()
            for key, part in groups.items()
        }
    ).T.rename_axis("period")
    frame = data.loc[data.period.isin(["May-Jun", "Jul-Aug"])].copy()
    if len(frame) != 19367 or not frame.date.between("2025-05-01", "2025-08-31").all():
        raise ValueError("Unexpected forecast coverage.")
    saved = pd.read_csv(
        folder / "fr011_calibration_predictions.csv",
        parse_dates=["date"],
        dtype={"load_id": str},
        usecols=["load_id", "date", "period", "actual", "EN", "LPD"],
    )
    saved = saved.set_index("load_id", verify_integrity=True).sort_index()
    pd.testing.assert_frame_equal(
        frame.sort_index(), saved[frame.columns], check_exact=False, rtol=0, atol=1e-8
    )
    frame = frame.join(blend(frame[["EN", "LPD"]]), validate="one_to_one")
    ref, detail, checks = assess(frame)
    checks = checks.drop(columns="gain_vs_base")
    detail.to_csv(folder / "fr011_blend_metrics.csv")
    checks.to_csv(folder / "fr011_blend_checks.csv")
    frame.to_csv(folder / "fr011_blend_predictions.csv", index_label="load_id")
    medians.to_csv(folder / "fr011_blend_reference_median_ae.csv")
    print("LPD weights on log price: EN_LPD25 = 25%, EN_LPD50 = 50%.")
    print("Both require the complete same-day market batch.")
    print("MAE in USD per shipment")
    print(detail.mae.unstack().round(4).to_string())
    print(f"Stronger pooled reference: {ref}. Positive gains favor the blend.")
    print(checks.T.to_string())
    print("[PASS] 19,367 matched loads. No fitting, weight search or submission writes.")


if __name__ == "__main__":
    run(Path(__file__).resolve().parents[1] / "artifacts/metrics")
