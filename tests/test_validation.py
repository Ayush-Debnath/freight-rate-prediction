"""Automated tests for dataset integrity and schema validation."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from freight_rate.integrity import DatasetIntegrityError, verify_dataset_integrity
from freight_rate.validation import (
    FEATURE_COLUMNS,
    SchemaValidationError,
    validate_december_inputs,
    validate_frame,
)


@pytest.fixture
def sample_manifest(tmp_path: Path) -> tuple[Path, Path]:
    """Create a temporary dataset and matching integrity manifest."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()

    content = b"load_id,distance\nTR-000001,360\n"

    dataset_path = data_dir / "sample.csv"
    dataset_path.write_bytes(content)

    manifest = {
        "datasets": {
            "sample.csv": {
                "size_bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        }
    }

    manifest_path = tmp_path / "manifest.yaml"
    manifest_path.write_text(
        yaml.safe_dump(manifest),
        encoding="utf-8",
    )

    return data_dir, manifest_path


@pytest.fixture
def sample_development() -> pd.DataFrame:
    """Create a small development dataset with valid shipment records."""
    dataframe = pd.DataFrame(
        {
            "load_id": ["TR-000001", "TR-000002", "TR-000003"],
            "pickup": ["Lexington", "Richmond", "Baltimore"],
            "delivery": ["Fort Wayne", "Baltimore", "Richmond"],
            "pickup_lat": [38.04, 37.54, 39.29],
            "pickup_lon": [-84.50, -77.43, -76.61],
            "delivery_lat": [41.08, 39.29, 37.54],
            "delivery_lon": [-85.14, -76.61, -77.43],
            "distance": [360.0, 180.0, 182.0],
            "equipment": ["Dry Van", "Reefer", "Flatbed"],
            "weight": [32000.0, np.nan, 25000.0],
            "date": ["2025-01-01", "2025-01-02", "2025-01-03"],
            "market_index": [1.05, 1.10, np.nan],
            "quote_signal": [2.1, 2.3, 2.0],
            "posted_rate": [750.0, 425.0, 390.0],
        }
    )

    text_columns = ["load_id", "pickup", "delivery", "equipment", "date"]

    return dataframe.astype(dict.fromkeys(text_columns, "string"))


@pytest.fixture
def sample_december() -> pd.DataFrame:
    """Create a valid December prediction template."""
    dates = pd.date_range("2025-12-01", "2025-12-31")

    dataframe = pd.DataFrame(
        {
            "pickup": "Lexington",
            "delivery": "Fort Wayne",
            "distance": 360,
            "equipment": "Dry Van",
            "weight": 32000,
            "date": dates.strftime("%Y-%m-%d"),
            "predicted_rate": np.nan,
        }
    )

    return dataframe.astype(
        {
            "pickup": "string",
            "delivery": "string",
            "equipment": "string",
            "date": "string",
        }
    )


def check_sample_frame(dataframe: pd.DataFrame) -> None:
    """Apply the development schema to a three-record test dataset."""
    validate_frame(
        dataframe,
        name="Test development",
        expected_columns=[*FEATURE_COLUMNS, "posted_rate"],
        expected_rows=3,
        id_prefix="TR",
        date_range=("2025-01-01", "2025-01-03"),
    )


@pytest.mark.unit
def test_valid_dataset_integrity(
    sample_manifest: tuple[Path, Path],
) -> None:
    """Accept original dataset contents."""
    data_dir, manifest_path = sample_manifest

    results = verify_dataset_integrity(data_dir, manifest_path)

    assert len(results) == 1
    assert results[0].filename == "sample.csv"


@pytest.mark.unit
def test_missing_dataset(
    sample_manifest: tuple[Path, Path],
) -> None:
    """Reject a missing source dataset."""
    data_dir, manifest_path = sample_manifest

    (data_dir / "sample.csv").unlink()

    with pytest.raises(DatasetIntegrityError, match="file is missing"):
        verify_dataset_integrity(data_dir, manifest_path)


@pytest.mark.unit
def test_corrupted_dataset(
    sample_manifest: tuple[Path, Path],
) -> None:
    """Detect content corruption even when file size remains unchanged."""
    data_dir, manifest_path = sample_manifest

    dataset = data_dir / "sample.csv"

    original = dataset.read_bytes()
    corrupted = original.replace(b"360", b"999")

    assert len(original) == len(corrupted)

    dataset.write_bytes(corrupted)

    with pytest.raises(DatasetIntegrityError, match="SHA-256 mismatch"):
        verify_dataset_integrity(data_dir, manifest_path)


@pytest.mark.unit
def test_changed_file_size(
    sample_manifest: tuple[Path, Path],
) -> None:
    """Reject truncated or unexpectedly extended files."""
    data_dir, manifest_path = sample_manifest

    (data_dir / "sample.csv").write_bytes(b"truncated")

    with pytest.raises(DatasetIntegrityError, match="size mismatch"):
        verify_dataset_integrity(data_dir, manifest_path)


@pytest.mark.unit
def test_valid_schema(sample_development: pd.DataFrame) -> None:
    """Accept valid records with permitted missing features."""
    check_sample_frame(sample_development)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("column", "value", "expected_error"),
    [
        ("posted_rate", np.nan, "Missing values"),
        ("load_id", "TR-000002", "Duplicate load IDs"),
        ("load_id", "TR-999999", "Identifier mismatch"),
        ("distance", np.inf, "Non-finite"),
        ("pickup", "   ", "Blank strings"),
        ("date", "2025-02-30", "calendar coverage"),
        ("quote_signal", np.nan, "Missing values"),
    ],
)
def test_invalid_schema_values(
    sample_development: pd.DataFrame,
    column: str,
    value: object,
    expected_error: str,
) -> None:
    """Reject invalid shipment values."""
    sample_development.loc[0, column] = value

    with pytest.raises(SchemaValidationError, match=expected_error):
        check_sample_frame(sample_development)


@pytest.mark.unit
def test_missing_column(sample_development: pd.DataFrame) -> None:
    """Reject missing schema columns."""
    invalid = sample_development.drop(columns="distance")

    with pytest.raises(SchemaValidationError, match="Unexpected columns"):
        check_sample_frame(invalid)


@pytest.mark.unit
def test_invalid_row_count(sample_development: pd.DataFrame) -> None:
    """Reject incomplete datasets."""
    invalid = sample_development.iloc[:2]

    with pytest.raises(SchemaValidationError, match="Expected 3 rows"):
        check_sample_frame(invalid)


@pytest.mark.unit
def test_invalid_numeric_dtype(sample_development: pd.DataFrame) -> None:
    """Reject numeric fields stored as strings."""
    sample_development["distance"] = sample_development["distance"].astype("string")

    with pytest.raises(SchemaValidationError, match="numeric values"):
        check_sample_frame(sample_development)


@pytest.mark.unit
def test_valid_december_inputs(sample_december: pd.DataFrame) -> None:
    """Accept the original fixed December shipment scenario."""
    validate_december_inputs(sample_december)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("column", "value", "expected_error"),
    [
        ("weight", 35000, "expected weight"),
        ("distance", 500, "expected distance"),
        ("equipment", "Reefer", "expected equipment"),
        ("pickup", "Chicago", "expected pickup"),
        ("delivery", "Houston", "expected delivery"),
        ("predicted_rate", 900.0, "placeholders"),
        ("date", "2025-12-02", "calendar coverage"),
    ],
)
def test_invalid_december_inputs(
    sample_december: pd.DataFrame,
    column: str,
    value: object,
    expected_error: str,
) -> None:
    """Reject changes to fixed December prediction inputs."""
    sample_december.loc[0, column] = value

    with pytest.raises(SchemaValidationError, match=expected_error):
        validate_december_inputs(sample_december)
