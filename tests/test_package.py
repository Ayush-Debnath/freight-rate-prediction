"""Tests for package installation and project metadata."""

import tomllib
from importlib.metadata import distribution
from pathlib import Path

import pytest

import freight_rate


@pytest.mark.unit
def test_package_import() -> None:
    """Verify that the freight_rate package is importable."""
    assert freight_rate.__name__ == "freight_rate"
    assert freight_rate.__file__ is not None
    assert Path(freight_rate.__file__).is_file()


@pytest.mark.unit
def test_package_metadata() -> None:
    """Verify that installed metadata matches the project configuration."""
    project_root = Path(__file__).resolve().parents[1]

    with (project_root / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]

    installed = distribution("freight-rate-prediction")

    assert installed.metadata["Name"] == project["name"]
    assert installed.version == project["version"]
