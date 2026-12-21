"""Execute integrity and schema validation for all assessment datasets."""

from pathlib import Path

from freight_rate.config import ConfigurationError, load_config
from freight_rate.data import load_datasets
from freight_rate.integrity import DatasetIntegrityError
from freight_rate.validation import SchemaValidationError, validate_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Validate assessment datasets before downstream processing."""
    print("=" * 85)
    print("FREIGHT RATE PREDICTION - DATA CONTRACT VALIDATION")
    print("=" * 85)

    try:
        config = load_config(PROJECT_ROOT)
        print("\n[PASS] Project configuration loaded.")

        datasets = load_datasets(config)
        print("[PASS] Source dataset integrity verified.")
        print("[PASS] All assessment datasets loaded.")

        validate_datasets(datasets)

    except (
        OSError,
        ConfigurationError,
        DatasetIntegrityError,
        SchemaValidationError,
        ValueError,
    ) as error:
        print(f"\n[FAILED] {error}")
        raise SystemExit(1) from error

    print("\nDATASET SCHEMAS")
    print("-" * 85)

    frames = {
        "Development": datasets.development,
        "Validation": datasets.validation,
        "Prediction template": datasets.prediction_template,
        "December inputs": datasets.december_inputs,
    }

    print(f"{'Dataset':<30} {'Rows':>12} {'Columns':>12} {'Status':>12}")

    for name, dataframe in frames.items():
        print(f"{name:<30} {len(dataframe):>12,} {len(dataframe.columns):>12} {'PASSED':>12}")

    print("\nIDENTIFIER VALIDATION")
    print("-" * 85)

    print("[PASS] Development identifiers are unique and complete.")
    print("[PASS] Validation identifiers are unique and complete.")
    print("[PASS] Prediction template identifiers are unique and complete.")
    print("[PASS] Development and validation identifiers are disjoint.")
    print("[PASS] Validation and template identifiers match.")
    print("[PASS] Validation and template ordering matches.")

    print("\nTEMPORAL VALIDATION")
    print("-" * 85)

    print("[PASS] Development calendar: 2025-01-01 to 2025-10-31.")
    print("[PASS] Validation calendar: 2025-11-01 to 2025-12-31.")
    print("[PASS] December calendar: 2025-12-01 to 2025-12-31.")

    print("\nFEATURE AND TARGET VALIDATION")
    print("-" * 85)

    print("[PASS] Expected column names and ordering.")
    print("[PASS] Expected string and numeric data types.")
    print("[PASS] Missing values restricted to permitted columns.")
    print("[PASS] Non-missing numeric values are finite.")
    print("[PASS] Development target is present and complete.")
    print("[PASS] Validation target is absent.")
    print("[PASS] Original prediction placeholders are empty.")
    print("[PASS] December fixed shipment inputs are correct.")

    print("\n" + "=" * 85)
    print("[SUCCESS] All dataset contracts passed.")
    print("=" * 85)


if __name__ == "__main__":
    main()
