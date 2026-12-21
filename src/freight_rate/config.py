"""Centralized project configuration and path management."""

from dataclasses import dataclass
from pathlib import Path

import yaml


class ConfigurationError(ValueError):
    """Raised when project configuration is invalid."""


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved project directories and file paths."""

    root: Path
    data: Path
    manifest: Path
    models: Path
    metrics: Path
    figures: Path
    reports: Path
    scorer_results: Path


@dataclass(frozen=True)
class DatasetPaths:
    """Original assessment dataset locations."""

    development: Path
    validation: Path
    prediction_template: Path
    december_inputs: Path


@dataclass(frozen=True)
class OutputPaths:
    """Generated prediction and chart locations."""

    validation_predictions: Path
    december_predictions: Path
    december_chart: Path


@dataclass(frozen=True)
class ProjectConfig:
    """Complete project configuration."""

    name: str
    random_seed: int
    paths: ProjectPaths
    datasets: DatasetPaths
    outputs: OutputPaths


def resolve_path(root: Path, value: str) -> Path:
    """Resolve a relative path while preventing directory traversal."""
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError("Configured paths must be non-empty strings.")

    relative_path = Path(value)

    if relative_path.is_absolute() or relative_path.anchor:
        raise ConfigurationError(f"Absolute paths are not allowed: {value}")

    resolved_path = (root / relative_path).resolve()

    if not resolved_path.is_relative_to(root):
        raise ConfigurationError(f"Path escapes its allowed directory: {value}")

    return resolved_path


def load_config(project_root: Path) -> ProjectConfig:
    """Load and validate configuration from the project directory."""
    root = Path(project_root).resolve()
    config_path = root / "configs" / "config.yaml"

    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open(encoding="utf-8") as file:
            raw_config = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML configuration: {error}") from error

    if not isinstance(raw_config, dict):
        raise ConfigurationError("Configuration must be a YAML mapping.")

    required_sections = ("project", "paths", "datasets", "outputs")

    for section in required_sections:
        if not isinstance(raw_config.get(section), dict):
            raise ConfigurationError(f"Missing or invalid section: {section}")

    project = raw_config["project"]
    paths = raw_config["paths"]
    datasets = raw_config["datasets"]
    outputs = raw_config["outputs"]

    name = project.get("name")
    random_seed = project.get("random_seed")

    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError("Project name must be a non-empty string.")

    if type(random_seed) is not int or not 0 <= random_seed < 2**32:
        raise ConfigurationError("Random seed must be a valid unsigned 32-bit integer.")

    try:
        project_paths = ProjectPaths(
            root=root,
            data=resolve_path(root, paths["data"]),
            manifest=resolve_path(root, paths["manifest"]),
            models=resolve_path(root, paths["models"]),
            metrics=resolve_path(root, paths["metrics"]),
            figures=resolve_path(root, paths["figures"]),
            reports=resolve_path(root, paths["reports"]),
            scorer_results=resolve_path(root, paths["scorer_results"]),
        )

        dataset_paths = DatasetPaths(
            development=resolve_path(project_paths.data, datasets["development"]),
            validation=resolve_path(project_paths.data, datasets["validation"]),
            prediction_template=resolve_path(
                project_paths.data,
                datasets["prediction_template"],
            ),
            december_inputs=resolve_path(
                project_paths.data,
                datasets["december_inputs"],
            ),
        )

        output_paths = OutputPaths(
            validation_predictions=resolve_path(
                root,
                outputs["validation_predictions"],
            ),
            december_predictions=resolve_path(
                root,
                outputs["december_predictions"],
            ),
            december_chart=resolve_path(root, outputs["december_chart"]),
        )

    except KeyError as error:
        raise ConfigurationError(f"Missing configuration key: {error.args[0]}") from error

    input_files = (
        dataset_paths.development,
        dataset_paths.validation,
        dataset_paths.prediction_template,
        dataset_paths.december_inputs,
    )

    output_files = (
        output_paths.validation_predictions,
        output_paths.december_predictions,
        output_paths.december_chart,
    )

    if len(set(input_files)) != len(input_files):
        raise ConfigurationError("Dataset paths must be unique.")

    if len(set(output_files)) != len(output_files):
        raise ConfigurationError("Output paths must be unique.")

    for output_file in output_files:
        if output_file.is_relative_to(project_paths.data):
            raise ConfigurationError(
                f"Outputs cannot be written inside the raw data directory: {output_file}"
            )

    return ProjectConfig(
        name=name,
        random_seed=random_seed,
        paths=project_paths,
        datasets=dataset_paths,
        outputs=output_paths,
    )


def create_output_directories(config: ProjectConfig) -> None:
    """Create required output directories without modifying raw data."""
    directories = (
        config.paths.models,
        config.paths.metrics,
        config.paths.figures,
        config.paths.reports,
        config.paths.scorer_results,
        config.outputs.validation_predictions.parent,
        config.outputs.december_predictions.parent,
        config.outputs.december_chart.parent,
    )

    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
