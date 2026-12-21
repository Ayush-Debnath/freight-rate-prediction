"""Validate freight assessment schemas, identifiers and date coverage."""

import numpy as np
import pandas as pd

from freight_rate.data import FreightDatasets

FEATURE_COLUMNS = [
    "load_id",
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "date",
    "market_index",
    "quote_signal",
]

TEXT_COLUMNS = {
    "load_id",
    "pickup",
    "delivery",
    "equipment",
    "date",
}

NULLABLE_COLUMNS = {
    "weight",
    "market_index",
}

DECEMBER_FIXED_VALUES = {
    "pickup": "Lexington",
    "delivery": "Fort Wayne",
    "distance": 360,
    "equipment": "Dry Van",
    "weight": 32000,
}


class SchemaValidationError(ValueError):
    """Raised when an assessment dataset violates its data contract."""


def validate_frame(
    dataframe: pd.DataFrame,
    *,
    name: str,
    expected_columns: list[str],
    expected_rows: int,
    id_prefix: str | None = None,
    date_range: tuple[str, str] | None = None,
) -> None:
    """Validate structure, data types, identifiers and calendar coverage."""

    def require(condition: bool, message: str) -> None:
        """Raise a dataset-specific validation error when a check fails."""
        if not condition:
            raise SchemaValidationError(f"{name}: {message}")

    require(
        list(dataframe.columns) == expected_columns,
        f"Unexpected columns or column order. Found {list(dataframe.columns)}",
    )

    require(
        len(dataframe) == expected_rows,
        f"Expected {expected_rows:,} rows, found {len(dataframe):,}",
    )

    for column in expected_columns:
        series = dataframe[column]

        if column == "predicted_rate":
            require(
                series.isna().all(),
                "Original prediction placeholders must be empty.",
            )
            continue

        if column not in NULLABLE_COLUMNS:
            require(
                series.notna().all(),
                f"Missing values detected in {column}.",
            )

        if column in TEXT_COLUMNS:
            require(
                isinstance(series.dtype, pd.StringDtype),
                f"{column} must use the Pandas string dtype.",
            )

            require(
                series.str.strip().ne("").all(),
                f"Blank strings detected in {column}.",
            )

        else:
            require(
                series.dtype.kind in "iuf",
                f"{column} must contain numeric values.",
            )

            require(
                np.isfinite(series.dropna()).all(),
                f"Non-finite numeric values detected in {column}.",
            )

    if id_prefix is not None:
        identifiers = dataframe["load_id"]

        require(
            identifiers.is_unique,
            "Duplicate load IDs detected.",
        )

        expected_ids = {f"{id_prefix}-{index:06d}" for index in range(1, expected_rows + 1)}

        actual_ids = set(identifiers)

        missing_ids = expected_ids - actual_ids
        unexpected_ids = actual_ids - expected_ids

        require(
            actual_ids == expected_ids,
            (
                "Identifier mismatch. "
                f"Missing IDs: {len(missing_ids)}, "
                f"unexpected IDs: {len(unexpected_ids)}."
            ),
        )

    if date_range is not None:
        expected_dates = set(
            pd.date_range(
                start=date_range[0],
                end=date_range[1],
            ).strftime("%Y-%m-%d")
        )

        actual_dates = set(dataframe["date"])

        require(
            actual_dates == expected_dates,
            (
                "Invalid or incomplete calendar coverage. "
                f"Missing dates: {len(expected_dates - actual_dates)}, "
                f"unexpected dates: {len(actual_dates - expected_dates)}."
            ),
        )


def validate_december_inputs(dataframe: pd.DataFrame) -> None:
    """Validate the fixed December prediction scenario."""
    validate_frame(
        dataframe,
        name="December inputs",
        expected_columns=[
            *DECEMBER_FIXED_VALUES,
            "date",
            "predicted_rate",
        ],
        expected_rows=31,
        date_range=("2025-12-01", "2025-12-31"),
    )

    for column, expected_value in DECEMBER_FIXED_VALUES.items():
        matches = dataframe[column].eq(expected_value).fillna(False)

        if not matches.all():
            raise SchemaValidationError(
                f"December inputs: expected {column} = {expected_value}. "
                f"Invalid rows: {(~matches).sum()}."
            )


def validate_identifier_alignment(datasets: FreightDatasets) -> None:
    """Validate identifier separation and prediction template alignment."""
    development_ids = datasets.development["load_id"]
    validation_ids = datasets.validation["load_id"]
    template_ids = datasets.prediction_template["load_id"]

    overlapping_ids = set(development_ids) & set(validation_ids)

    if overlapping_ids:
        raise SchemaValidationError(
            f"Development and validation share {len(overlapping_ids)} load IDs."
        )

    if set(validation_ids) != set(template_ids):
        raise SchemaValidationError("Validation and prediction template identifiers do not match.")

    if validation_ids.tolist() != template_ids.tolist():
        raise SchemaValidationError("Validation and prediction template identifier order differs.")


def validate_datasets(datasets: FreightDatasets) -> None:
    """Execute all structural validation checks."""
    validate_frame(
        datasets.development,
        name="Development",
        expected_columns=[*FEATURE_COLUMNS, "posted_rate"],
        expected_rows=48_000,
        id_prefix="TR",
        date_range=("2025-01-01", "2025-10-31"),
    )

    validate_frame(
        datasets.validation,
        name="Validation",
        expected_columns=FEATURE_COLUMNS,
        expected_rows=12_000,
        id_prefix="TE",
        date_range=("2025-11-01", "2025-12-31"),
    )

    validate_frame(
        datasets.prediction_template,
        name="Prediction template",
        expected_columns=["load_id", "predicted_rate"],
        expected_rows=12_000,
        id_prefix="TE",
    )

    validate_december_inputs(datasets.december_inputs)

    validate_identifier_alignment(datasets)
