"""Inspect original freight datasets before cleaning and modelling."""

from pathlib import Path

import pandas as pd

from freight_rate.config import load_config
from freight_rate.data import load_datasets

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def inspect_dataset(name: str, dataframe: pd.DataFrame) -> None:
    """Display structural information about a dataset."""
    print("\n" + "=" * 100)
    print(name.upper())
    print("=" * 100)

    rows, columns = dataframe.shape

    memory_mib = dataframe.memory_usage(deep=True).sum() / (1024**2)

    print(f"Rows             : {rows:,}")
    print(f"Columns          : {columns}")
    print(f"Memory usage     : {memory_mib:.2f} MiB")
    print(f"Total cells      : {dataframe.size:,}")
    print(f"Missing cells    : {dataframe.isna().sum().sum():,}")
    print(f"Duplicate rows   : {dataframe.duplicated().sum():,}")
    print(f"Target available : {'posted_rate' in dataframe.columns}")

    print("\nCOLUMN PROFILE")
    print("-" * 100)

    profile = pd.DataFrame(
        {
            "dtype": dataframe.dtypes.astype(str),
            "non_null": dataframe.notna().sum(),
            "missing": dataframe.isna().sum(),
            "missing_pct": dataframe.isna().mean().mul(100).round(4),
            "unique": dataframe.nunique(dropna=True),
        }
    )

    print(profile.to_string())

    if "load_id" in dataframe.columns:
        print("\nIDENTIFIER SUMMARY")
        print("-" * 100)

        print(f"Unique load IDs    : {dataframe['load_id'].nunique():,}")
        print(f"Missing load IDs   : {dataframe['load_id'].isna().sum():,}")
        print(f"Duplicate load IDs : {dataframe['load_id'].duplicated().sum():,}")

    if "date" in dataframe.columns:
        print("\nDATE SUMMARY")
        print("-" * 100)

        parsed_dates = pd.to_datetime(
            dataframe["date"],
            format="%Y-%m-%d",
            errors="coerce",
        )

        invalid_dates = (dataframe["date"].notna() & parsed_dates.isna()).sum()

        print(f"Earliest date : {parsed_dates.min()}")
        print(f"Latest date   : {parsed_dates.max()}")
        print(f"Unique dates  : {parsed_dates.nunique():,}")
        print(f"Invalid dates : {invalid_dates:,}")
        print(f"Missing dates : {dataframe['date'].isna().sum():,}")

    print("\nFIRST THREE RECORDS")
    print("-" * 100)
    print(dataframe.head(3).to_string(index=False))


def compare_datasets(
    development: pd.DataFrame,
    validation: pd.DataFrame,
    prediction_template: pd.DataFrame,
    december_inputs: pd.DataFrame,
) -> None:
    """Compare feature availability and identifier alignment."""
    print("\n" + "=" * 100)
    print("CROSS-DATASET COMPARISON")
    print("=" * 100)

    development_columns = set(development.columns)
    validation_columns = set(validation.columns)
    december_columns = set(december_inputs.columns)

    shared_columns = development_columns & validation_columns

    print(f"\nShared development and validation columns: {len(shared_columns)}")

    for column in sorted(shared_columns):
        print(f"  - {column}")

    print("\nDevelopment-only columns:")
    print(sorted(development_columns - validation_columns))

    print("\nValidation-only columns:")
    print(sorted(validation_columns - development_columns))

    print("\nValidation columns unavailable in December inputs:")
    print(sorted(validation_columns - december_columns))

    print("\nDecember-only columns compared with validation:")
    print(sorted(december_columns - validation_columns))

    development_ids = set(development["load_id"].dropna())
    validation_ids = set(validation["load_id"].dropna())
    template_ids = set(prediction_template["load_id"].dropna())

    print("\nIDENTIFIER ALIGNMENT")
    print("-" * 100)

    print(f"Development-validation ID overlap : {len(development_ids & validation_ids):,}")

    print(f"Validation IDs absent in template  : {len(validation_ids - template_ids):,}")

    print(f"Template IDs absent in validation  : {len(template_ids - validation_ids):,}")

    print(
        "Validation-template order matches  : "
        f"{validation['load_id'].equals(prediction_template['load_id'])}"
    )

    print("\nSHARED COLUMN MISSINGNESS COMPARISON")
    print("-" * 100)

    shared = sorted(shared_columns)

    missingness = pd.DataFrame(
        {
            "development_pct": development[shared].isna().mean().mul(100),
            "validation_pct": validation[shared].isna().mean().mul(100),
        }
    )

    missingness["difference_pp"] = missingness["validation_pct"] - missingness["development_pct"]

    print(missingness.round(4).to_string())


def main() -> None:
    """Load and inspect all original assessment datasets."""
    config = load_config(PROJECT_ROOT)

    print("=" * 100)
    print("FREIGHT RATE PREDICTION - INITIAL DATA INSPECTION")
    print("=" * 100)

    datasets = load_datasets(config)

    print("\n[SUCCESS] Dataset integrity verified.")
    print("[SUCCESS] All four datasets loaded.")

    inspect_dataset("Development dataset", datasets.development)

    inspect_dataset("Validation dataset", datasets.validation)

    inspect_dataset(
        "Validation prediction template",
        datasets.prediction_template,
    )

    inspect_dataset("December chart inputs", datasets.december_inputs)

    compare_datasets(
        development=datasets.development,
        validation=datasets.validation,
        prediction_template=datasets.prediction_template,
        december_inputs=datasets.december_inputs,
    )

    print("\n" + "=" * 100)
    print("[SUCCESS] Initial dataset inspection completed.")
    print("=" * 100)


if __name__ == "__main__":
    main()
