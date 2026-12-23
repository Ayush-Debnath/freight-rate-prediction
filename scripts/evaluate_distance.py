"""FR-011 fixed mileage hinges and matched forward evaluation for F10 variants."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate_calibration import assess
from review_calibration_bias import aligned
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

from freight_rate.experiments import INPUTS
from freight_rate.model_registry import build_candidate
from freight_rate.splits import build_split_plan

BASE = "F10/price/EN-0.001-0.95"


def hinges(x):
    """Allow slope changes at both knots while keeping price continuous."""
    if x.shape[1] != 20 or "distance" not in x:
        raise ValueError("Expected the original 20 F10 features.")
    miles = x.distance.to_numpy(dtype=float)
    if not np.isfinite(miles).all() or (miles <= 0).any():
        raise ValueError("Invalid distance.")
    return x.assign(above_500=np.maximum(miles - 500, 0), above_1500=np.maximum(miles - 1500, 0))


def compare(dev, root, change, name, estimator=None):
    references = aligned(root / "artifacts/metrics")
    plan = build_split_plan(dev[["load_id", "date"]], root / "configs/validation.yaml")
    dates = pd.to_datetime(dev.date)
    parts = []
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        for split, (period, n) in zip(
            plan.folds[1:], (("May-Jun", 19110), ("Jul-Aug", 28806)), strict=True
        ):
            past = dates.iloc[split.train_idx]
            later = dates.iloc[split.eval_idx]
            if len(past) != n or not past.max() < later.min() <= later.max() < pd.Timestamp(
                "2025-09-01"
            ):
                raise ValueError("Unsafe training or evaluation dates.")
            train, test = (
                dev.iloc[idx].set_index("load_id", verify_integrity=True)
                for idx in (split.train_idx, split.eval_idx)
            )
            block = references.loc[references.period.eq(period)]
            if (
                set(test.index) != set(block.index)
                or not train.index.intersection(test.index).empty
            ):
                raise ValueError("Invalid shipment coverage.")
            block = block.loc[test.index].copy()
            np.testing.assert_array_equal(block.date.to_numpy(), later.to_numpy())
            np.testing.assert_allclose(
                block.actual, test.posted_rate.to_numpy(float), atol=1e-8, rtol=0
            )
            x, z, y = train[INPUTS], test[INPUTS], train.posted_rate
            base = build_candidate(BASE).fit(x, y)
            np.testing.assert_allclose(base.predict(z), block.EN, atol=1e-4, rtol=0)
            steps = base.pipeline_.named_steps
            a, b = (change(steps["features"].transform(frame)) for frame in (x, z))
            if not (
                a.index.equals(x.index) and b.index.equals(z.index) and a.columns.equals(b.columns)
            ):
                raise ValueError("Changed feature order or shipment alignment.")
            learner = steps["model"] if estimator is None else estimator
            model = make_pipeline(clone(steps["scale"]), clone(learner))
            pred = model.fit(a, y.to_numpy(float)).predict(b)
            if pred.shape != (len(test),) or not np.isfinite(pred).all() or (pred <= 0).any():
                raise ValueError("Invalid forecast. No clipping allowed.")
            print(f"{period} | train {len(x):,} | score {len(z):,} | features {a.shape[1]}")
            parts.append(block.assign(**{name: pred}))
    frame = pd.concat(parts, verify_integrity=True)
    if len(frame) != 19367:
        raise ValueError("Incomplete comparison.")
    return frame


def report(frame, root, tag):
    ref, detail, checks = assess(frame)
    out = root / "artifacts/metrics"
    detail.to_csv(out / f"fr011_{tag}_metrics.csv")
    checks.to_csv(out / f"fr011_{tag}_checks.csv")
    frame.to_csv(out / f"fr011_{tag}_predictions.csv", index_label="load_id")
    print(f"MAE in USD per shipment. Stronger pooled reference: {ref}")
    print(detail.mae.unstack().round(4).to_string())
    print(checks.T.to_string())
    print("[PASS] Matched 19,367 rows and reproduced EN. No submission writes.")


def run(dev, root):
    report(compare(dev, root, hinges, "EN_hinges"), root, "distance")


if __name__ == "__main__":
    from freight_rate.config import load_config
    from freight_rate.data import load_datasets

    project = Path(__file__).resolve().parents[1]
    run(load_datasets(load_config(project)).development, project)
