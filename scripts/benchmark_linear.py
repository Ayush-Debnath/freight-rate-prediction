"""FR-006: compare linear models and audit the strongest settings per family."""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import INPUTS, run_experiments
from freight_rate.feature_pipeline import FreightFeatureTransformer
from freight_rate.splits import build_split_plan

# Calendar, market, feature count, pooled Step 8.4 reference MAE
DESIGNS = {
    "F10": ("none", "interaction", 20, 104.5200),
    "F08": ("cyclic", "interaction", 22, 104.9670),
    "F05": ("cyclic", "none", 21, 140.1262),
}


def build_models():
    """Alpha grids are estimator-specific. All models fit prices in dollars."""
    regressors = {"OLS": LinearRegression()}
    for alpha in (0.1, 1.0, 10.0, 100.0):
        regressors[f"Ridge-{alpha:g}"] = Ridge(alpha=alpha, solver="svd")
    for alpha in (0.001, 0.01, 0.1):
        for ratio in (0.5, 0.95):
            regressors[f"EN-{alpha:g}-{ratio:g}"] = ElasticNet(
                alpha=alpha,
                l1_ratio=ratio,
                precompute=True,
                max_iter=100_000,
                tol=1e-7,
                selection="cyclic",
            )
    return {
        f"{code}/{name}": make_pipeline(
            FreightFeatureTransformer(
                nonlinear=True, geography=True, calendar=calendar, market=market
            ),
            StandardScaler(),
            clone(regressor),
        )
        for code, (calendar, market, _, _) in DESIGNS.items()
        for name, regressor in regressors.items()
    }


def compare(result):
    board = result.leaderboard.set_index("model", verify_integrity=True).copy()
    board["design"] = board.index.str.split("/").str[0]
    board["family"] = board.index.str.split("/").str[1].str.split("-").str[0]
    folds = result.folds.pivot(index="model", columns="fold", values="eval_mae")
    if folds.shape != (33, 3) or folds.isna().any().any() or not board.n.eq(29222).all():
        raise ValueError("Unexpected model or fold coverage.")
    for code, (_, _, _, reference) in DESIGNS.items():
        baseline = f"{code}/OLS"
        np.testing.assert_allclose(board.at[baseline, "mae"], reference, atol=0.001, rtol=0)
        names = board.index[board.design.eq(code)]
        board.loc[names, "gain_vs_ols"] = board.at[baseline, "mae"] - board.loc[names, "mae"]
        board.loc[names, "fold_wins"] = folds.loc[names].lt(folds.loc[baseline]).sum(axis=1)
    board["fold_wins"] = board.fold_wins.astype(int)
    return board.sort_values("mae", kind="stable")


def audit_coefficients(dev, config, models, winners, result):
    """Refit nine shortlisted models on the original folds and verify predictions."""
    plan = build_split_plan(dev[["load_id", "date"]], config)
    expected = result.predictions.set_index(["model", "load_id"])["predicted_rate"]
    records = []
    for fold in plan.folds:
        train = dev.iloc[fold.train_idx].set_index("load_id")
        test = dev.iloc[fold.eval_idx].set_index("load_id")
        for name in winners.index:
            fitted = clone(models[name]).fit(train[INPUTS], train["posted_rate"])
            predictions = fitted.predict(test[INPUTS])
            np.testing.assert_allclose(
                predictions, expected.loc[name].loc[test.index], atol=1e-6, rtol=1e-8
            )
            labels = fitted[0].get_feature_names_out()
            if len(labels) != DESIGNS[winners.at[name, "design"]][2]:
                raise ValueError(f"Unexpected schema for {name}")
            # Divide out each fold's scale so slopes have consistent units across folds.
            beta = fitted[-1].coef_
            records.append(
                pd.DataFrame(
                    {
                        "model": name,
                        "fold": fold.name,
                        "feature": labels,
                        "scaled_coef": beta,
                        "original_unit_coef": beta / fitted[1].scale_,
                        "iterations": getattr(fitted[-1], "n_iter_", None),
                    }
                )
            )
    detail = pd.concat(records, ignore_index=True)
    stability = detail.groupby(["model", "feature"]).original_unit_coef.agg(
        ["mean", "std", "min", "max"]
    )
    stability["sign_change"] = (stability["min"] < 0) & (stability["max"] > 0)
    return detail, stability.reset_index()


def plot_gains(board, path):
    fig = Figure(figsize=(12, 6), layout="constrained")
    groups = list(DESIGNS)
    labels = [key.split("/")[1] for key in build_models() if key.startswith("F10/")][1:]
    for ax, code in zip(fig.subplots(1, 3, sharey=True, sharex=True), groups, strict=True):
        gains = board.loc[[f"{code}/{k}" for k in labels], "gain_vs_ols"].to_numpy()
        bars = ax.barh(range(len(labels)), gains, color=np.where(gains > 0, "#087f78", "#bd5d28"))
        ax.bar_label(bars, fmt="%+.3f", padding=4, fontsize=9)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.4, -0.6)
        ax.set_title(f"{code}   /   OLS ${board.at[code + '/OLS', 'mae']:.2f}")
        ax.axvline(0, color="#263344", lw=1)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.margins(x=0.25)
    fig.suptitle("MAE reduction versus ordinary least squares by feature set", weight="bold")
    fig.supxlabel(
        "USD per shipment   •   Positive values favor regularization   •   EN labels show alpha and L1 ratio",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)


def benchmark(dev, root):
    config = root / "configs" / "validation.yaml"
    models = build_models()
    print("Running 33 models across three temporal folds...", flush=True)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        result = run_experiments(dev, config, models)
        board = compare(result)
        winners = board.drop_duplicates(["design", "family"]).copy()
        print("Verifying coefficients and predictions for nine finalists...", flush=True)
        detail, stability = audit_coefficients(dev, config, models, winners, result)
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    result.save(metrics, "fr006_linear")
    winners["sign_changes"] = stability.groupby("model").sign_change.sum()
    winners["mean_active"] = (
        detail.scaled_coef.abs()
        .gt(1e-8)
        .groupby([detail.model, detail.fold])
        .sum()
        .groupby(level=0)
        .mean()
    )
    winners.to_csv(metrics / "fr006_linear_shortlist.csv")
    detail.to_csv(metrics / "fr006_linear_coefficients.csv", index=False)
    stability.to_csv(metrics / "fr006_linear_stability.csv", index=False)
    plot_gains(board, figures / "22_linear_regularization.png")
    cols = [
        "mae",
        "gain_vs_ols",
        "fold_wins",
        "worst_fold_mae",
        "mean_bias",
        "mean_mae_gap",
        "rmse",
        "nonpositive_predictions",
        "mean_active",
        "sign_changes",
    ]
    print(winners[cols].round(4).to_string())
    print("All OLS references and shortlisted predictions verified.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    benchmark(load_datasets(load_config(project)).development, project)
