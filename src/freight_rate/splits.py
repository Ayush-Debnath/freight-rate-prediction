"""Chronological splitting for freight rate model evaluation."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class TemporalSplit:
    """Positional indices for one chronological evaluation window."""

    name: str
    train_idx: np.ndarray
    eval_idx: np.ndarray


@dataclass(frozen=True)
class SplitPlan:
    """Development folds and a separately reserved final holdout."""

    folds: tuple[TemporalSplit, ...]
    holdout: TemporalSplit


def build_split_plan(
    frame: pd.DataFrame,
    config_path: Path,
) -> SplitPlan:
    """Build expanding-window splits using shipment dates.

    Returned indices must be used with DataFrame.iloc on the
    same row ordering used to construct the split plan.
    """

    settings = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    if not isinstance(settings, dict):
        raise ValueError("Validation configuration must be a mapping.")

    starts = settings.get("fold_starts")

    if not isinstance(starts, list) or not starts:
        raise ValueError("Expected a nonempty list of fold starts.")

    required_columns = {"load_id", "date"}

    missing_columns = required_columns.difference(frame.columns)

    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    ids = frame["load_id"].astype("string").str.strip()

    if ids.isna().any() or ids.eq("").any() or not ids.is_unique:
        raise ValueError("Load IDs must be complete and unique.")

    dates = pd.to_datetime(
        frame["date"],
        format="%Y-%m-%d",
        errors="raise",
    )

    calendar = pd.date_range(
        "2025-01-01",
        "2025-10-31",
        freq="D",
    )

    observed_calendar = pd.DatetimeIndex(dates.unique()).sort_values()

    if dates.isna().any() or not observed_calendar.equals(calendar):
        raise ValueError("Expected complete January-October 2025 calendar coverage.")

    holdout_start = pd.Timestamp("2025-09-01")

    horizon = pd.DateOffset(months=2)

    def make_split(
        name: str,
        start: pd.Timestamp,
    ) -> TemporalSplit:
        """Create one training and evaluation partition."""

        train = np.flatnonzero(dates < start)

        evaluation = np.flatnonzero((dates >= start) & (dates < start + horizon))

        if not train.size or not evaluation.size:
            raise ValueError(f"{name} has an empty partition.")

        return TemporalSplit(
            name=name,
            train_idx=train,
            eval_idx=evaluation,
        )

    folds = []

    previous_end = calendar[0]

    for number, value in enumerate(starts, 1):
        if not isinstance(value, str):
            raise ValueError("Fold starts must be ISO date strings.")

        start = pd.to_datetime(
            value,
            format="%Y-%m-%d",
            errors="raise",
        )

        if pd.isna(start) or start != start.normalize() or start.day != 1:
            raise ValueError("Fold starts must be month boundaries.")

        if start < previous_end or start + horizon > holdout_start:
            raise ValueError("Fold is out of order, overlaps or enters the holdout.")

        folds.append(
            make_split(
                name=f"Fold {number}",
                start=start,
            )
        )

        previous_end = start + horizon

    holdout = make_split(
        name="Final holdout",
        start=holdout_start,
    )

    return SplitPlan(
        folds=tuple(folds),
        holdout=holdout,
    )
