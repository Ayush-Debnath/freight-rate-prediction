"""Check frozen assignments and optionally the original FR-008 workstation exports."""

import argparse
import hashlib
from pathlib import Path

import yaml

ASSIGNMENTS = {"validation": "F10/price/EN-0.001-0.95", "december": "F05/rpm/OLS"}
EXPORTS = {
    "validation_predictions.csv": (
        "f8a5fa720efe2e1e5d48c41b59bf06177b6fdd39b0db798e93b3d69b7baddb3d"
    ),
    "scorer_results/december_predictions.csv": (
        "bcd58f612f702d5dff4be2bbdfa4de39d1c86f62de7913ccb94b1003e5a5c743"
    ),
    "scorer_results/candidate_december.png": (
        "0ac541816057ea174568c9308ea415f60460d3bfc5c1426aee78e0072130b4a3"
    ),
}


def check(root, verify_exports=False):
    plan = yaml.safe_load((root / "configs/model_selection.yaml").read_text(encoding="utf-8"))
    if plan["holdout"]["policy"] != "report_only" or str(plan["holdout"]["start"]) != "2025-09-01":
        raise ValueError("Unexpected holdout policy or start.")
    for track, model in ASSIGNMENTS.items():
        if plan["tracks"][track]["primary"] != model:
            raise ValueError(f"Changed model for {track}")
        print(f"[PASS] {track} | {model}")
    print("[PASS] September-October remains report-only.")
    if verify_exports:
        for name, expected in EXPORTS.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Original workstation fingerprint mismatch for {name}")
            print(f"[PASS] SHA-256 | {name}")
    print("No model fitting, evaluation or writes.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-exports", action="store_true")
    check(Path(__file__).resolve().parents[1], parser.parse_args().verify_exports)
