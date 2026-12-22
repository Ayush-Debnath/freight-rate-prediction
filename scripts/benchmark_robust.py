"""FR-006. Evaluate robust losses and target transformations in shipment dollars."""

import warnings
from math import ceil
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted
from threadpoolctl import threadpool_limits

from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import run_experiments
from freight_rate.feature_pipeline import FreightFeatureTransformer

DESIGNS = {
    "F10": ("none", "interaction", 104.5200),
    "F08": ("cyclic", "interaction", 104.9670),
    "F05": ("cyclic", "none", 140.1262),
}
TARGETS = ("price", "log_price", "rpm")


class FreightTargetRegressor(RegressorMixin, BaseEstimator):
    """Fit on one target scale and return unclipped dollar predictions."""

    def __init__(self, estimator, target):
        self.estimator = estimator
        self.target = target

    @staticmethod
    def _miles(X):
        miles = X["distance"].to_numpy(dtype=float)
        if not np.isfinite(miles).all() or (miles <= 0).any():
            raise ValueError("RPM requires finite positive distances.")
        return miles

    def fit(self, X, y):
        values = np.asarray(y, dtype=float)
        if values.shape != (len(X),) or not np.isfinite(values).all():
            raise ValueError("Expected one finite price per row.")
        if self.target == "log_price":
            if (values <= 0).any():
                raise ValueError("Log prices require positive targets.")
            values = np.log(values)
        elif self.target == "rpm":
            values = values / self._miles(X)
        elif self.target != "price":
            raise ValueError("Unknown target.")
        self.estimator_ = clone(self.estimator).fit(X, values)
        return self

    def predict(self, X):
        check_is_fitted(self, "estimator_")
        pred = self.estimator_.predict(X)
        if self.target == "log_price":
            return np.exp(pred)
        if self.target == "rpm":
            return pred * self._miles(X)
        return pred


def build_models():
    learners = {
        "OLS": LinearRegression(),
        "Huber": HuberRegressor(epsilon=1.35, alpha=0.0, max_iter=3000, tol=1e-7),
    }
    return {
        f"{code}/{target}/{name}": FreightTargetRegressor(
            make_pipeline(
                FreightFeatureTransformer(
                    nonlinear=True, geography=True, calendar=calendar, market=market
                ),
                StandardScaler(),
                clone(learner),
            ),
            target,
        )
        for code, (calendar, market, _) in DESIGNS.items()
        for target in TARGETS
        for name, learner in learners.items()
    }


def compare(result):
    board = result.leaderboard.set_index("model", verify_integrity=True).copy()
    folds = result.folds.pivot(index="model", columns="fold", values="eval_mae")
    if folds.shape != (18, 3) or folds.isna().any().any() or not board.n.eq(29222).all():
        raise ValueError("Unexpected fold coverage.")
    for code, (_, _, reference) in DESIGNS.items():
        base = f"{code}/price/OLS"
        np.testing.assert_allclose(board.at[base, "mae"], reference, atol=0.001, rtol=0)
        names = board.index[board.index.str.startswith(code + "/")]
        board.loc[names, "gain_usd"] = board.at[base, "mae"] - board.loc[names, "mae"]
        board.loc[names, "fold_wins"] = folds.loc[names].lt(folds.loc[base]).sum(axis=1)
    # Each model's largest errors are diagnosed only after all shipments are scored.
    for name, rows in result.predictions.groupby("model"):
        errors = rows.absolute_error
        tail = errors.nlargest(ceil(len(errors) / 100))
        board.loc[name, "tail_n"] = len(tail)
        board.loc[name, "tail_abs_pct"] = 100 * tail.sum() / errors.sum()
        board.loc[name, "tail_squared_pct"] = 100 * (tail**2).sum() / (errors**2).sum()
    return board


def plot_results(board, path):
    fig = Figure(figsize=(12, 6), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    labels = ["Price", "Log price", "Rate per mile"]
    positions = np.arange(3)
    for ax, code in zip(axes, DESIGNS, strict=True):
        for name, offset, color in [("OLS", -0.18, "#165e74"), ("Huber", 0.18, "#dd790b")]:
            values = [board.at[f"{code}/{target}/{name}", "mae"] for target in TARGETS]
            bars = ax.bar(positions + offset, values, 0.35, label=name, color=color)
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_xticks(positions, labels)
        ax.set_title(code + ("   •   no market index" if code == "F05" else "   •   market index"))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.set_ylim(0, board.mae.max() * 1.18)
    axes[0].set_ylabel("Mean absolute error (USD per shipment)")
    axes[0].legend(loc="upper left", ncols=2, frameon=False)
    fig.suptitle("Freight pricing error by training target and loss", weight="bold", fontsize=16)
    fig.supxlabel(
        "March–August 2025   •   29,222 out-of-time shipments   •   Lower is better", fontsize=10
    )
    fig.savefig(path, dpi=180)


def benchmark(dev, root):
    print("Running 18 configurations across three temporal folds...", flush=True)
    with warnings.catch_warnings(), threadpool_limits(limits=1):
        warnings.simplefilter("error", ConvergenceWarning)
        result = run_experiments(dev, root / "configs" / "validation.yaml", build_models())
    board = compare(result)
    metrics = root / "artifacts" / "metrics"
    figures = root / "artifacts" / "figures"
    figures.mkdir(exist_ok=True, parents=True)
    result.save(metrics, "fr006_robust")
    board.to_csv(metrics / "fr006_robust_comparisons.csv")
    plot_results(board, figures / "23_robust_pricing.png")
    cols = [
        "mae",
        "gain_usd",
        "fold_wins",
        "worst_fold_mae",
        "mean_bias",
        "rmse",
        "p95_ae",
        "within_10_pct",
        "tail_abs_pct",
        "tail_squared_pct",
        "nonpositive_predictions",
    ]
    print(board[cols].round(4).to_string())
    print("Gains compare against price OLS within each feature set.")
    print("Tail shares use the 293 largest absolute errors per model. All rows retained.")
    print("Verified all three OLS references and 29,222 shipments per configuration.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    benchmark(load_datasets(load_config(project)).development, project)
