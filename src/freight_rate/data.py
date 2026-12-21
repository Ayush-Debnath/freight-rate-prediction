"""Load original freight assessment datasets without data cleaning."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from freight_rate.config import ProjectConfig
from freight_rate.integrity import verify_dataset_integrity


@dataclass(frozen=True)
class FreightDatasets:
    """Container for the four original assessment datasets."""

    development: pd.DataFrame
    validation: pd.DataFrame
    prediction_template: pd.DataFrame
    december_inputs: pd.DataFrame


def load_csv(file_path: Path) -> pd.DataFrame:
    """Load a CSV while preserving identifiers and original date strings."""
    if not file_path.is_file():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    dataframe = pd.read_csv(
        file_path,
        encoding="utf-8-sig",
        dtype={
            "load_id": "string",
            "pickup": "string",
            "delivery": "string",
            "equipment": "string",
            "date": "string",
        },
        keep_default_na=False,
        na_values=[""],
        skip_blank_lines=False,
        low_memory=False,
        on_bad_lines="error",
    )

    if dataframe.empty:
        raise ValueError(f"Dataset contains no observations: {file_path.name}")

    return dataframe


def load_datasets(config: ProjectConfig) -> FreightDatasets:
    """Verify source integrity and load all assessment datasets."""
    integrity_results = verify_dataset_integrity(
        data_dir=config.paths.data,
        manifest_path=config.paths.manifest,
    )

    verified_files = {
        (config.paths.data / result.filename).resolve() for result in integrity_results
    }

    configured_files = {
        config.datasets.development,
        config.datasets.validation,
        config.datasets.prediction_template,
        config.datasets.december_inputs,
    }

    if verified_files != configured_files:
        raise ValueError("Configured datasets do not match the verified dataset manifest.")

    return FreightDatasets(
        development=load_csv(config.datasets.development),
        validation=load_csv(config.datasets.validation),
        prediction_template=load_csv(config.datasets.prediction_template),
        december_inputs=load_csv(config.datasets.december_inputs),
    )
