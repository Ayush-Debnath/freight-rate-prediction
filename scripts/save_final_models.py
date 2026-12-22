"""Save local FR-008 models or verify them against an independent full refit.

Only load trusted, locally generated joblib files. Checksums detect accidental changes.
"""

import argparse
import hashlib
import json
import platform
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from check_prediction_strategy import EXPECTED, check
from refit_final import refit, training_data
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/models/fr008"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def versions():
    packages = ["joblib", "numpy", "pandas", "scipy", "scikit-learn", "xgboost"]
    return {"python": platform.python_version(), **{p: version(p) for p in packages}}


def fingerprint(x, y):
    hashed = pd.util.hash_pandas_object(x.assign(posted_rate=y), index=True)
    return hashlib.sha256(hashed.to_numpy().tobytes()).hexdigest()


def load_models(directory=BUNDLE):
    """Read the two trusted local pipelines after verifying both files."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["schema"] != 1
        or manifest["versions"] != versions()
        or manifest["assignments"] != EXPECTED
    ):
        raise ValueError("Incompatible model manifest, versions or assignments.")
    paths = {track: directory / f"{track}.joblib" for track in EXPECTED}
    for track, path in paths.items():
        if sha(path) != manifest["models"][track]["sha256"]:
            raise ValueError(f"Checksum mismatch for {track}.")
    models = {}
    for track, path in paths.items():
        model = joblib.load(path)
        if (
            model.fitted_candidate_ != EXPECTED[track]
            or model.candidate != EXPECTED[track]
            or list(model.feature_names_) != manifest["models"][track]["features"]
        ):
            raise ValueError(f"Unexpected saved model for {track}.")
        models[track] = model
    return models


def compare(directory, original, x, y):
    info = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if info["training_sha256"] != fingerprint(x, y) or info["rows"] != len(y):
        raise ValueError("Development inputs, target or row order changed.")
    restored = load_models(directory)
    records = []
    with threadpool_limits(limits=1):
        for track, model in restored.items():
            inputs = x.drop(columns="market_index") if track == "december" else x
            before = original[track].predict(inputs)
            after = model.predict(inputs)
            if after.shape != (len(y),) or not np.isfinite(after).all() or (after <= 0).any():
                raise ValueError(f"Invalid restored prices for {track}.")
            np.testing.assert_allclose(after, before, rtol=0, atol=1e-7)
            records.append(
                {
                    "track": track,
                    "model": EXPECTED[track],
                    "rows": len(y),
                    "max_delta_usd": float(np.max(np.abs(before - after))),
                    "sha256": info["models"][track]["sha256"],
                }
            )
    return pd.DataFrame(records)


def save(directory, models, x, y):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temp:
        stage = Path(temp) / "bundle"
        stage.mkdir()
        manifest = {
            "schema": 1,
            "created_utc": datetime.now(UTC).isoformat(),
            "versions": versions(),
            "assignments": EXPECTED,
            "rows": len(y),
            "training_sha256": fingerprint(x, y),
            "training_start": "2025-01-01",
            "training_end": "2025-10-31",
            "selection_file_sha256": sha(ROOT / "configs/model_selection.yaml"),
            "output_unit": "USD per shipment",
            "models": {},
        }
        for track, model in models.items():
            path = stage / f"{track}.joblib"
            joblib.dump(model, path, compress=3)
            manifest["models"][track] = {
                "sha256": sha(path),
                "features": list(model.feature_names_),
                "estimator": model.pipeline_.named_steps["model"].get_params(deep=False),
            }
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        report = compare(stage, models, x, y)
        if directory.exists():
            raise FileExistsError("Existing bundle preserved. Use --verify.")
        stage.rename(directory)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="Compare existing models with a fresh refit."
    )
    args = parser.parse_args()
    if BUNDLE.exists() and not args.verify:
        raise FileExistsError("Existing bundle preserved. Run with --verify.")
    if args.verify and not BUNDLE.is_dir():
        raise FileNotFoundError("Create the local bundle first.")
    check(ROOT)
    dev = load_datasets(load_config(ROOT)).development
    x, y = training_data(dev)
    models, summary, parameters = refit(dev)
    metrics = ROOT / "artifacts/metrics"
    for suffix, current in [("summary", summary), ("parameters", parameters)]:
        prior = pd.read_csv(metrics / f"fr008_refit_{suffix}.csv")
        pd.testing.assert_frame_equal(prior, current, check_dtype=False, rtol=1e-8, atol=1e-7)
    if args.verify:
        info = json.loads((BUNDLE / "manifest.json").read_text(encoding="utf-8"))
        if info["selection_file_sha256"] != sha(ROOT / "configs/model_selection.yaml"):
            raise ValueError("Model selection file changed.")
        report = compare(BUNDLE, models, x, y)
        report.to_csv(metrics / "fr008_reload_check.csv", index=False)
        print("[PASS] Independent refit matches saved pipelines.")
    else:
        report = save(BUNDLE, models, x, y)
        print("[PASS] Round trip verified. Saved both pipelines in artifacts/models/fr008.")
    print(report.drop(columns="sha256").to_string(index=False))
    print("Development prices only. No submission files written.")


if __name__ == "__main__":
    main()
