"""Generate the fixed December scenario without touching the source template."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from refit_final import training_data
from save_final_models import BUNDLE, EXPECTED, ROOT, fingerprint, load_models, sha
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets

FIXED = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360,
    "equipment": "Dry Van",
    "weight": 32000,
}
DATES = pd.date_range("2025-12-01", "2025-12-31")
OUTPUT = ROOT / "scorer_results/december_predictions.csv"


def predict(model, template):
    if list(template.columns) != [*FIXED, "date", "predicted_rate"] or len(template) != 31:
        raise ValueError("Expected 31 rows with the original seven columns.")
    if not template.predicted_rate.isna().all():
        raise ValueError("December input prices must be empty.")
    for name, value in FIXED.items():
        if template[name].isna().any() or not template[name].eq(value).all():
            raise ValueError(f"Unexpected fixed field: {name}")
    dates = pd.to_datetime(template.date)
    if set(dates) != set(DATES):
        raise ValueError("Expected each December 2025 date exactly once.")
    if model.fitted_candidate_ != EXPECTED["december"]:
        raise ValueError("Incorrect December estimator.")
    x = template.drop(columns="predicted_rate").copy()
    x["date"] = dates
    with threadpool_limits(limits=1):
        # The registered predictor already returns total shipment dollars.
        prices = model.predict(x)
        np.testing.assert_allclose(prices, model.predict(x.iloc[::-1])[::-1], rtol=0, atol=1e-7)
        explicit = x.copy()
        lookup = model.pipeline_.named_steps["features"].city_lookup_
        for side in ("pickup", "delivery"):
            for axis in ("lat", "lon"):
                explicit[f"{side}_{axis}"] = x[side].map(lookup[axis])
        if explicit.isna().any().any():
            raise ValueError("Incomplete coordinate reconstruction.")
        np.testing.assert_allclose(prices, model.predict(explicit), rtol=0, atol=1e-7)
        rpm = model.pipeline_.predict(x)
        np.testing.assert_allclose(prices, rpm * 360, rtol=0, atol=1e-7)
    out = template.copy()
    out["date"] = dates.dt.strftime("%Y-%m-%d")
    out["predicted_rate"] = np.round(prices, 2)
    if not np.isfinite(prices).all() or out.predicted_rate.le(0).any():
        raise ValueError("Invalid December prices.")
    if not out.groupby(dates.dt.dayofweek).predicted_rate.nunique().eq(1).all():
        raise ValueError("Repeated weekdays differ for the fixed shipment.")
    return out


def verify(path, expected):
    saved = pd.read_csv(path)
    pd.testing.assert_frame_equal(
        saved, expected.reset_index(drop=True), check_dtype=False, check_exact=True
    )


def export(path, expected):
    if path.exists():
        raise FileExistsError("Existing December file preserved. Use --verify.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        expected.to_csv(staged, index=False, float_format="%.2f", lineterminator="\n")
        verify(staged, expected)
        path.hardlink_to(staged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Verify the saved CSV without writing."
    )
    args = parser.parse_args()
    data = load_datasets(load_config(ROOT))
    manifest = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
    x, y = training_data(data.development)
    if (
        manifest["training_sha256"] != fingerprint(x, y)
        or manifest["selection_file_sha256"] != sha(ROOT / "configs/model_selection.yaml")
        or manifest["output_unit"] != "USD per shipment"
    ):
        raise ValueError("Training data, selection or price unit mismatch.")
    audit = pd.read_csv(ROOT / "artifacts/metrics/fr008_reload_check.csv").set_index(
        "track", verify_integrity=True
    )
    row = audit.loc["december"]
    if (
        row.sha256 != sha(BUNDLE / "december.joblib")
        or row.model != EXPECTED["december"]
        or row.rows != len(x)
        or not 0 <= row.max_delta_usd <= 1e-7
    ):
        raise ValueError("Run save_final_models.py --verify for the current bundle.")
    out = predict(load_models()["december"], data.december_inputs)
    if not args.verify:
        export(OUTPUT, out)
    verify(OUTPUT, out)
    print("[PASS] 31 dates, fixed shipment, coordinate lookup, USD conversion and CSV verified.")
    ordered = out.sort_values("date")
    days = pd.to_datetime(ordered.date).dt.day_name()
    print(
        ordered.groupby(days, sort=False)
        .predicted_rate.agg(["size", "first"])
        .rename(columns={"first": "USD", "size": "days"})
    )
    print(f"Average daily estimate USD {out.predicted_rate.mean():.2f}")
    print(f"{OUTPUT.name} SHA-256 {sha(OUTPUT)}")


if __name__ == "__main__":
    main()
