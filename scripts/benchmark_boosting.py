"""FR-006. Benchmark CPU XGBoost and LightGBM across three temporal folds."""

from pathlib import Path

import numpy as np
from benchmark_robust import FreightTargetRegressor
from benchmark_trees import REFERENCES, plot_results
from benchmark_trees import build_models as tree_models
from lightgbm import LGBMRegressor
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import run_experiments
from freight_rate.feature_pipeline import FreightFeatureTransformer


def build_models():
    """Keep the Step 8.7 references, training windows and feature definitions fixed."""
    previous = tree_models()
    models = {name: previous[name] for name in (f"{k}/{v[0]}" for k, v in REFERENCES.items())}
    common = {"n_estimators": 250, "learning_rate": 0.05, "random_state": 42, "n_jobs": 2}
    for code, calendar, market in (("F10", "none", "interaction"), ("F05", "cyclic", "none")):
        features = FreightFeatureTransformer(
            nonlinear=True, geography=True, calendar=calendar, market=market
        )
        for loss, xgb, lgb in (
            ("L1", "reg:absoluteerror", "regression_l1"),
            ("L2", "reg:squarederror", "regression_l2"),
        ):
            learners = {
                "XGB": XGBRegressor(
                    **common,
                    objective=xgb,
                    tree_method="hist",
                    device="cpu",
                    max_depth=4,
                    min_child_weight=20,
                    reg_lambda=1.0,
                ),
                "LGB": LGBMRegressor(
                    **common,
                    objective=lgb,
                    num_leaves=16,
                    min_child_samples=20,
                    deterministic=True,
                    force_col_wise=True,
                    verbosity=-1,
                ),
            }
            for target in ("price", "rpm"):
                for family, learner in learners.items():
                    models[f"{code}/{target}/{family}-{loss}"] = FreightTargetRegressor(
                        make_pipeline(clone(features), clone(learner)), target
                    )
    return models


def evaluate(dev, root):
    with threadpool_limits(limits=1, user_api="blas"):
        return run_experiments(dev, root / "configs" / "validation.yaml", build_models())


def report(result, root):
    board = result.leaderboard.set_index("model", verify_integrity=True).copy()
    folds = result.folds.pivot(index="model", columns="fold", values="eval_mae")
    if folds.shape != (18, 3) or folds.isna().any().any() or not board.n.eq(29222).all():
        raise ValueError("Unexpected configuration or fold coverage.")
    if set(board.index) != set(build_models()):
        raise ValueError("Unexpected model names.")
    for code, (label, reference) in REFERENCES.items():
        base = f"{code}/{label}"
        np.testing.assert_allclose(board.at[base, "mae"], reference, atol=0.001, rtol=0)
        names = board.index[board.index.str.startswith(code + "/")]
        gains = folds.loc[base] - folds.loc[names]
        board.loc[names, "gain_usd"] = board.at[base, "mae"] - board.loc[names, "mae"]
        board.loc[names, "fold_wins"] = gains.gt(0).sum(axis=1)
        for fold in folds.columns:
            board.loc[names, f"{fold} gain"] = gains[fold]
        cols = [
            "mae",
            "gain_usd",
            "fold_wins",
            "worst_fold_mae",
            "mean_mae_gap",
            "rmse",
            "mean_bias",
            "within_10_pct",
            "nonpositive_predictions",
        ]
        print(f"\n{code} compared with {label}. Positive gains lower MAE.")
        print(board.loc[names, cols].round(4).to_string())
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    result.save(metrics, "fr006_boosting")
    board.to_csv(metrics / "fr006_boosting_comparisons.csv")
    plot_results(board, figures / "25_boosting_benchmarks.png")
    print("Verified both references and 29,222 evaluation shipments per model.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    print("Running 18 configurations across three folds on CPU...", flush=True)
    report(evaluate(load_datasets(load_config(project)).development, project), project)
