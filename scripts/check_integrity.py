"""Run integrity checks against the original assessment datasets."""

from pathlib import Path

from freight_rate.config import ConfigurationError, load_config
from freight_rate.integrity import DatasetIntegrityError, verify_dataset_integrity

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Execute dataset integrity verification and display results."""
    print("=" * 75)
    print("FREIGHT RATE PREDICTION - DATASET INTEGRITY CHECK")
    print("=" * 75)

    try:
        config = load_config(PROJECT_ROOT)

        results = verify_dataset_integrity(
            data_dir=config.paths.data,
            manifest_path=config.paths.manifest,
        )

    except (OSError, ConfigurationError, DatasetIntegrityError) as error:
        print(f"\n[FAILED] {error}")
        raise SystemExit(1) from error

    print(f"\n{'Dataset':<40} {'Size (bytes)':>15} {'Status':>12}")
    print("-" * 75)

    for result in results:
        print(f"{result.filename:<40} {result.size_bytes:>15,} {'PASSED':>12}")

    total_bytes = sum(result.size_bytes for result in results)

    print("-" * 75)
    print(f"Datasets verified : {len(results)}")
    print(f"Total bytes       : {total_bytes:,}")
    print(f"Total size (MiB)  : {total_bytes / (1024**2):.2f}")
    print("=" * 75)
    print("[SUCCESS] All dataset integrity checks passed.")


if __name__ == "__main__":
    main()
