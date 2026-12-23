"""Rebuild the FR-008 submission from original inputs, or check a trusted local run."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ("train_test", "validation", "validation_predictions_template", "december_chart_inputs")
EXPORTS = (
    "validation_predictions.csv",
    "scorer_results/december_predictions.csv",
    "scorer_results/candidate_december.png",
)


def script(name, *args):
    return (f"scripts/{name}.py", *args)


def workflow(verify=False):
    checks = [
        script(name) for name in ("check_integrity", "validate_data", "check_calibration_protocol")
    ]
    final = [
        script("predict_validation", "--verify"),
        script("predict_december", "--verify"),
        script("check_calibration_protocol", "--verify-exports"),
    ]
    if verify:
        return checks + [script("check_selection"), script("check_prediction_strategy")] + final
    stages = [
        "check_baselines",
        "benchmark_baselines",
        "ablate_features",
        "benchmark_linear",
        "benchmark_robust",
        "benchmark_trees",
        "benchmark_boosting",
        "audit_extreme_errors",
        "profile_extreme_errors",
        "shortlist_models",
        "check_selection",
        "check_registry",
        "audit_validation_drift",
        "check_prediction_strategy",
        "refit_final",
        "save_final_models",
    ]
    scorer = (
        "score.py",
        "--predictions",
        EXPORTS[0],
        "--december-predictions",
        EXPORTS[1],
        "--output-dir",
        "scorer_results",
    )
    return (
        checks
        + [script(n) for n in stages]
        + [
            script("save_final_models", "--verify"),
            script("predict_validation"),
            script("predict_december"),
            script("audit_predictions"),
            scorer,
            *final,
        ]
    )


def preflight(root, steps, verify):
    required = {step[0] for step in steps} | {f"data/{name}.csv" for name in DATA}
    if verify:
        required.update(EXPORTS)
    missing = sorted(name for name in required if not (root / name).is_file())
    if missing:
        raise SystemExit("Missing files: " + ", ".join(missing))
    if verify:
        return
    for name in EXPORTS:
        if (root / name).exists():
            raise SystemExit(f"Preserving {name}. Use --verify or a fresh clone.")
    for directory in (
        "artifacts/metrics",
        "artifacts/figures",
        "artifacts/models",
        "scorer_results",
    ):
        folder = root / directory
        if folder.exists() and any(p.name != ".gitkeep" for p in folder.iterdir()):
            raise SystemExit(f"Preserving existing {directory}. Use --verify or a fresh clone.")


def main(argv=None, root=ROOT):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan", action="store_true", help="Print the rebuild sequence without executing it."
    )
    mode.add_argument(
        "--verify", action="store_true", help="Check existing trusted outputs without rebuilding."
    )
    args = parser.parse_args(argv)
    steps = workflow(args.verify)
    if not args.plan:
        preflight(root, steps, args.verify)
    for number, step in enumerate(steps, 1):
        print(f"[{number}/{len(steps)}] python {' '.join(step)}", flush=True)
        if args.plan:
            continue
        result = subprocess.run([sys.executable, *step], cwd=root, check=False)
        if result.returncode:
            print(
                f"Stopped at {step[0]} (exit {result.returncode}). Existing files retained.",
                file=sys.stderr,
            )
            return result.returncode
    if not args.plan:
        for name in EXPORTS:
            print(hashlib.sha256((root / name).read_bytes()).hexdigest(), name)
        print("[PASS] Both CSVs and the chart match the original workstation fingerprints.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
