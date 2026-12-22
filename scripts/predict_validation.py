"""Export total USD prices in template order from the trusted local FR-008 bundle."""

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
from freight_rate.experiments import INPUTS

COLUMNS = ["load_id", "predicted_rate"]
IDS = {f"TE-{i:06d}" for i in range(1, 12001)}


def check_ids(frame):
    if len(frame) != len(IDS) or set(frame.load_id) != IDS:
        raise ValueError("Expected each of the 12,000 validation IDs exactly once.")


def predict(model, validation, template):
    if list(template.columns) != COLUMNS or not template.predicted_rate.isna().all():
        raise ValueError("Expected the untouched prediction template.")
    check_ids(template)
    check_ids(validation)
    if "posted_rate" in validation or "predicted_rate" in validation:
        raise ValueError("Unexpected price field.")
    dates = pd.to_datetime(validation.date)
    if set(dates) != set(pd.date_range("2025-11-01", "2025-12-31")):
        raise ValueError("Unexpected validation calendar.")
    if model.fitted_candidate_ != EXPECTED["validation"]:
        raise ValueError("Unexpected validation estimator.")
    x = validation.set_index("load_id", verify_integrity=True)[INPUTS]
    if set(x.columns) & {"posted_rate", "load_id", "quote_signal", "predicted_rate"}:
        raise ValueError("Forbidden prediction input.")
    with threadpool_limits(limits=1):
        raw = pd.Series(model.predict(x), index=x.index)
        reverse = model.predict(x.iloc[::-1])[::-1]
    np.testing.assert_allclose(raw.to_numpy(), reverse, rtol=0, atol=1e-7)
    out = template.copy()
    out["predicted_rate"] = raw.reindex(template.load_id.tolist()).to_numpy().round(2)
    if not np.isfinite(out.predicted_rate).all() or out.predicted_rate.le(0).any():
        raise ValueError("Invalid USD predictions after rounding.")
    return out


def verify(path, expected):
    saved = pd.read_csv(path)
    check_ids(saved)
    if list(saved.columns) != COLUMNS or saved.load_id.tolist() != expected.load_id.tolist():
        raise ValueError("Export columns or template order changed.")
    np.testing.assert_array_equal(
        saved.predicted_rate.to_numpy(), expected.predicted_rate.to_numpy()
    )


def export(path, expected):
    if path.exists():
        raise FileExistsError("Existing export preserved. Use --verify to check it.")
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        expected.to_csv(staged, index=False, float_format="%.2f", lineterminator="\n")
        verify(staged, expected)
        path.hardlink_to(staged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Check existing CSV without writing.")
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
    row = audit.loc["validation"]
    if (
        row.sha256 != sha(BUNDLE / "validation.joblib")
        or row.model != EXPECTED["validation"]
        or row.rows != len(x)
        or not 0 <= row.max_delta_usd <= 1e-7
    ):
        raise ValueError("Run save_final_models.py --verify for the current bundle.")
    model = load_models()["validation"]
    result = predict(model, data.validation, data.prediction_template)
    path = ROOT / "validation_predictions.csv"
    if not args.verify:
        export(path, result)
    verify(path, result)
    print(f"[PASS] {len(result):,} ordered, unique IDs and positive USD prices.")
    print("[PASS] Reversed input order reproduced all prices within USD 0.0000001.")
    print(result.predicted_rate.describe(percentiles=[0.01, 0.5, 0.99]).round(2).to_string())
    print(f"{path.name} SHA-256 {sha(path)}")


if __name__ == "__main__":
    main()
