"""Verify project configuration and resolved paths."""

from dataclasses import fields
from pathlib import Path

from freight_rate.config import create_output_directories, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Display and verify project configuration."""
    config = load_config(PROJECT_ROOT)

    print("=" * 85)
    print("FREIGHT RATE PREDICTION - CONFIGURATION CHECK")
    print("=" * 85)

    print("\nPROJECT")
    print(f"Name        : {config.name}")
    print(f"Random seed : {config.random_seed}")

    print("\nPROJECT PATHS")

    for field in fields(config.paths):
        path = getattr(config.paths, field.name)
        print(f"{field.name:<25} {path}")

    print("\nDATASETS")

    for field in fields(config.datasets):
        path = getattr(config.datasets, field.name)

        if not path.is_file():
            raise FileNotFoundError(f"Dataset not found: {path}")

        print(f"{field.name:<25} {path.name:<40} [FOUND]")

    if not config.paths.manifest.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {config.paths.manifest}")

    print("\nOUTPUT FILES")

    for field in fields(config.outputs):
        path = getattr(config.outputs, field.name)
        print(f"{field.name:<25} {path}")

    create_output_directories(config)

    print("\nOUTPUT DIRECTORIES")

    directories = (
        config.paths.models,
        config.paths.metrics,
        config.paths.figures,
        config.paths.reports,
        config.paths.scorer_results,
    )

    for directory in directories:
        if not directory.is_dir():
            raise NotADirectoryError(f"Directory unavailable: {directory}")

        print(f"[READY] {directory.relative_to(config.paths.root)}")

    print("\n" + "=" * 85)
    print("[SUCCESS] Configuration verification passed.")


if __name__ == "__main__":
    main()
