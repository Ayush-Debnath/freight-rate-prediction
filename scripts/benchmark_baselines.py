"""Run and verify FR-006 reference models before exporting development diagnostics."""

from pathlib import Path

import numpy as np

from freight_rate.baselines import BASELINES, FreightBaselineRegressor
from freight_rate.config import load_config
from freight_rate.data import load_datasets
from freight_rate.experiments import run_experiments

REFERENCE = {
    "Historical Median": 1143.525988,
    "Median RPM": 239.107058,
    "Distance Regression": 200.245609,
}


def benchmark(development, root):
    models = {name: FreightBaselineRegressor(strategy) for name, strategy in BASELINES.items()}
    results = run_experiments(development, root / "configs" / "validation.yaml", models)
    board = results.leaderboard.set_index("model", verify_integrity=True)
    if (
        len(results.folds) != 9
        or len(results.predictions) != 87666
        or set(board.index) != set(REFERENCE)
    ):
        raise ValueError("Unexpected baseline coverage.")
    for name, expected in REFERENCE.items():
        np.testing.assert_allclose(board.loc[name, "mae"], expected, atol=1e-4, rtol=0)
        detail = results.folds.loc[results.folds.model.eq(name)]
        np.testing.assert_array_equal(detail.eval_n, [9855, 9696, 9671])
        np.testing.assert_allclose(
            np.average(detail.eval_mae, weights=detail.eval_n), board.loc[name, "mae"]
        )
        if hasattr(models[name], "strategy_"):
            raise RuntimeError("Original estimator was fitted in place.")

    print("Fold metrics in USD")
    cols = ["model", "fold", "train_mae", "eval_mae", "mae_gap", "eval_mean_bias"]
    print(results.folds[cols].round(4).to_string(index=False))
    print("\nPooled out-of-time leaderboard")
    print(
        board[["n", "mae", "rmse", "wape_pct", "mean_bias", "within_10_pct"]].round(4).to_string()
    )
    print("\nStability and timing")
    print(
        board[["std_fold_mae", "worst_fold_mae", "total_fit_seconds", "total_eval_predict_seconds"]]
        .round(5)
        .to_string()
    )
    results.save(root / "artifacts" / "metrics", "fr006_baselines")
    print("\n[PASS] Three references reproduced. Exported 87,666 model-shipment rows.")


if __name__ == "__main__":
    project = Path(__file__).resolve().parents[1]
    benchmark(load_datasets(load_config(project)).development, project)
