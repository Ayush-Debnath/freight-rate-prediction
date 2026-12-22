"""FR-006. Compare tree ensembles against linear models on the same temporal folds."""

from pathlib import Path

import numpy as np
from benchmark_robust import FreightTargetRegressor
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import run_experiments
from freight_rate.feature_pipeline import FreightFeatureTransformer

REFERENCES = {"F10": ("price/EN", 104.4926), "F05": ("rpm/OLS", 139.2135)}


def build_models():
    """Use fixed settings with no internal random validation split."""
    trees = {
        "RF": RandomForestRegressor(
            n_estimators=80, min_samples_leaf=10, max_features=0.7, n_jobs=2, random_state=42
        ),
        **{
            label: HistGradientBoostingRegressor(
                loss=loss,
                learning_rate=0.07,
                max_iter=180,
                max_leaf_nodes=15,
                min_samples_leaf=30,
                early_stopping=False,
                random_state=42,
            )
            for label, loss in (("HGB-L2", "squared_error"), ("HGB-L1", "absolute_error"))
        },
    }
    models = {}
    for code, calendar, market in (("F10", "none", "interaction"), ("F05", "cyclic", "none")):
        features = FreightFeatureTransformer(
            nonlinear=True, geography=True, calendar=calendar, market=market
        )
        reference = REFERENCES[code][0]
        linear = (
            ElasticNet(alpha=0.001, l1_ratio=0.95, precompute=True, max_iter=100_000, tol=1e-7)
            if code == "F10"
            else LinearRegression()
        )
        models[f"{code}/{reference}"] = FreightTargetRegressor(
            make_pipeline(clone(features), StandardScaler(), linear), reference.split("/")[0]
        )
        for target in ("price", "rpm"):
            for label, tree in trees.items():
                models[f"{code}/{target}/{label}"] = FreightTargetRegressor(
                    make_pipeline(clone(features), clone(tree)), target
                )
    return models


def evaluate(dev, root):
    with threadpool_limits(limits=1):
        return run_experiments(dev, root / "configs" / "validation.yaml", build_models())


def compare(result):
    board = result.leaderboard.set_index("model", verify_integrity=True).copy()
    folds = result.folds.pivot(index="model", columns="fold", values="eval_mae")
    if folds.shape != (14, 3) or folds.isna().any().any() or not board.n.eq(29222).all():
        raise ValueError("Unexpected configuration or fold coverage.")
    for code, (label, reference) in REFERENCES.items():
        base = f"{code}/{label}"
        np.testing.assert_allclose(board.at[base, "mae"], reference, atol=0.001, rtol=0)
        names = board.index[board.index.str.startswith(code + "/")]
        gains = folds.loc[base] - folds.loc[names]
        board.loc[names, "gain_usd"] = board.at[base, "mae"] - board.loc[names, "mae"]
        board.loc[names, "fold_wins"] = gains.gt(0).sum(axis=1)
        for fold in folds.columns:
            board.loc[names, f"{fold} gain"] = gains[fold]
    return board


def plot_results(board, path):
    fig = Figure(figsize=(12, 5), layout="constrained")
    for ax, (code, (label, _)) in zip(fig.subplots(1, 2), REFERENCES.items(), strict=True):
        selected = board.loc[board.index.str.startswith(code + "/")]
        labels = selected.index.str.split("/", n=1).str[1]
        colors = ["#59687f" if name == label else "#0d887e" for name in labels]
        bars = ax.barh(labels, selected.mae, color=colors, height=0.65)
        ax.bar_label(bars, fmt="$%.2f", padding=4, fontsize=9)
        ax.set_xlim(0, board.mae.max() * 1.23)
        ax.invert_yaxis()
        ax.set_title("F10 with market index" if code == "F10" else "F05 without market index")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("Mean absolute error per shipment (USD)", fontsize=16, weight="bold")
    fig.supxlabel(
        "March–August 2025   •   29,222 shipments   •   Gray bars show linear references",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)


def report(result, root):
    board = compare(result)
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    result.save(metrics, "fr006_trees")
    board.to_csv(metrics / "fr006_trees_comparisons.csv")
    plot_results(board, figures / "24_tree_benchmarks.png")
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
    for code, (label, _) in REFERENCES.items():
        print(f"\n{code} compared with {label}. Positive gains lower MAE.")
        print(board.loc[board.index.str.startswith(code + "/"), cols].round(4).to_string())
    print("Verified both references and 29,222 evaluation shipments per model.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    print("Running 14 configurations on three folds. Random Forest uses two workers.", flush=True)
    report(evaluate(load_datasets(load_config(project)).development, project), project)
