"""Verify the integrity of original freight assessment datasets."""

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml


class DatasetIntegrityError(ValueError):
    """Raised when a dataset fails integrity verification."""


@dataclass(frozen=True)
class IntegrityResult:
    """Store the verification result for an individual dataset."""

    filename: str
    size_bytes: int
    sha256: str


def calculate_sha256(file_path: Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    with file_path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_dataset_integrity(
    data_dir: Path,
    manifest_path: Path,
) -> list[IntegrityResult]:
    """Verify dataset existence, file sizes and SHA-256 checksums."""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    with manifest_path.open(encoding="utf-8") as file:
        manifest = yaml.safe_load(file)

    if not isinstance(manifest, dict):
        raise DatasetIntegrityError("Invalid dataset manifest.")

    datasets = manifest.get("datasets")

    if not isinstance(datasets, dict) or not datasets:
        raise DatasetIntegrityError("Manifest contains no dataset definitions.")

    results = []
    errors = []

    for filename, metadata in datasets.items():
        if (
            not isinstance(filename, str)
            or Path(filename).name != filename
            or not filename.endswith(".csv")
        ):
            raise DatasetIntegrityError(f"Invalid dataset filename: {filename!r}")

        if not isinstance(metadata, dict):
            raise DatasetIntegrityError(f"Invalid metadata for {filename}")

        expected_size = metadata.get("size_bytes")
        expected_hash = metadata.get("sha256")

        if type(expected_size) is not int or expected_size <= 0:
            raise DatasetIntegrityError(f"Invalid expected size for {filename}")

        if not isinstance(expected_hash, str) or not re.fullmatch(
            r"[a-fA-F0-9]{64}", expected_hash
        ):
            raise DatasetIntegrityError(f"Invalid SHA-256 checksum for {filename}")

        file_path = data_dir / filename

        if not file_path.is_file():
            errors.append(f"{filename}: file is missing")
            continue

        actual_size = file_path.stat().st_size

        if actual_size != expected_size:
            errors.append(
                f"{filename}: size mismatch (expected {expected_size}, found {actual_size})"
            )
            continue

        actual_hash = calculate_sha256(file_path)

        if actual_hash != expected_hash.lower():
            errors.append(
                f"{filename}: SHA-256 mismatch (expected {expected_hash}, found {actual_hash})"
            )
            continue

        results.append(
            IntegrityResult(
                filename=filename,
                size_bytes=actual_size,
                sha256=actual_hash,
            )
        )

    if errors:
        error_details = "\n".join(f"  - {error}" for error in errors)
        raise DatasetIntegrityError(f"Dataset integrity verification failed:\n{error_details}")

    return results
