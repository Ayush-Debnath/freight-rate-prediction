"""Replay FR-006 development folds and compare each forecast to its saved reference."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from check_selection import check_selection
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS, run_experiments
from freight_rate.model_registry import CANDIDATES, build_candidate

SOURCES = {
    "linear": {
        "F10/EN-0.001-0.95": "F10/price/EN-0.001-0.95",
        "F10/OLS": "F10/price/OLS",
        "F08/Ridge-1": "F08/price/Ridge-1",
        "F05/OLS": "F05/price/OLS",
    },
    "robust": {"F05/rpm/OLS": "F05/rpm/OLS"},
    "boosting": {"F05/rpm/XGB-L2": "F05/rpm/XGB-L2"},
}


def aligned(rows):
    data = rows.copy()
    data["load_id"] = data.load_id.astype("string")
    data["date"] = pd.to_datetime(data.date)
    if (
        data.load_id.isna().any()
        or len(data) != 29222
        or not data.date.between("2025-03-01", "2025-08-31").all()
    ):
        raise ValueError("Invalid development prediction coverage.")
    return data.set_index("load_id", verify_integrity=True).sort_index()


def verify(dev, root):
    metrics = root / "artifacts" / "metrics"
    plan = yaml.safe_load((root / "configs/model_selection.yaml").read_text(encoding="utf-8"))
    table = pd.read_csv(metrics / "fr006_shortlist.csv")
    check_selection(plan, table)
    expected = table.set_index("model", verify_integrity=True)
    if set(expected.index) != set(CANDIDATES):
        raise ValueError("Registry and shortlist disagree.")
    # Keep calendar metadata for split construction. Copy training and evaluation
    # values for January through August only, leaving later rows empty.
    meta = dev[["load_id", "date"]].reset_index(drop=True)
    use = pd.to_datetime(meta.date).lt("2025-09-01")
    if use.sum() != 38477:
        raise ValueError("Unexpected development window.")
    cols = [c for c in INPUTS if c != "date"] + ["posted_rate"]
    past = dev.loc[use.to_numpy(), cols].copy()
    past.index = meta.index[use]
    replay = meta.join(past)
    models = {key: build_candidate(key) for key in CANDIDATES}
    print("Replaying 18 development fits...", flush=True)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        result = run_experiments(replay, root / "configs/validation.yaml", models)
    records = []
    for source, aliases in SOURCES.items():
        path = metrics / f"fr006_{source}_predictions.csv"
        with pd.read_csv(path, chunksize=75000, dtype={"load_id": "string"}) as reader:
            saved = pd.concat([b.loc[b.model.isin(aliases)] for b in reader])
        for original, key in aliases.items():
            old = aligned(saved.loc[saved.model.eq(original)])
            new = aligned(result.predictions.loc[result.predictions.model.eq(key)])
            if (
                not new.index.equals(old.index)
                or not new.fold.eq(old.fold).all()
                or not new.date.eq(old.date).all()
            ):
                raise ValueError(f"Shipment alignment mismatch for {key}")
            np.testing.assert_allclose(new.posted_rate, old.posted_rate, atol=1e-6, rtol=0)
            delta = (new.predicted_rate - old.predicted_rate).abs()
            np.testing.assert_allclose(
                new.predicted_rate, old.predicted_rate, atol=1e-4, rtol=0, err_msg=key
            )
            ae = (new.predicted_rate - new.posted_rate).abs()
            scores = {"mae": ae.mean(), **ae.groupby(new.fold).mean().to_dict()}
            for name, value in scores.items():
                np.testing.assert_allclose(
                    value, expected.at[key, name], atol=1e-4, rtol=0, err_msg=key
                )
            records.append({"model": key, "rows": len(new), **scores, "max_delta_usd": delta.max()})
    report = pd.DataFrame(records).set_index("model", verify_integrity=True)
    if set(report.index) != set(CANDIDATES):
        raise ValueError("Incomplete replay.")
    report.to_csv(metrics / "fr007_registry_check.csv")
    print(report.round(8).to_string())
    print(f"[PASS] Verified {report.rows.sum():,} model-shipment predictions. Holdout excluded.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    verify(load_datasets(load_config(project)).development, project)
