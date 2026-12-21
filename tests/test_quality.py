"""Unit tests for freight data quality diagnostics."""

import numpy as np
import pandas as pd
import pytest

from freight_rate.quality import (
    coordinate_consistency,
    duplicate_profile,
    geographic_profile,
    haversine_distance,
    monthly_quality,
    pricing_profile,
    quality_flags,
    unseen_location_profile,
)


@pytest.fixture
def sample_shipments() -> pd.DataFrame:
    """Create synthetic freight records containing known quality issues."""
    return pd.DataFrame(
        {
            "load_id": ["TR-000001", "TR-000002", "TR-000003", "TR-000004"],
            "pickup": ["A", "B", "A", "B"],
            "delivery": ["B", "A", "B", "A"],
            "pickup_lat": [0.0, 0.0, 0.0, 0.0],
            "pickup_lon": [0.0, 1.0, 0.0, 1.0],
            "delivery_lat": [0.0, 0.0, 0.0, 0.0],
            "delivery_lon": [1.0, 0.0, 1.0, 0.0],
            "distance": [100.0, 110.0, 120.0, 130.0],
            "equipment": ["Dry Van", "Reefer", "Flatbed", "Dry Van"],
            "weight": [32000.0, -25000.0, np.nan, 0.0],
            "date": [
                "2025-01-01",
                "2025-01-02",
                "2025-02-01",
                "2025-02-02",
            ],
            "market_index": [1.0, 1.1, np.nan, 0.9],
            "quote_signal": [2.0, 2.1, 2.2, 2.3],
            "posted_rate": [200.0, 230.0, 260.0, 300.0],
        }
    )


@pytest.mark.unit
def test_weight_quality_flags(sample_shipments: pd.DataFrame) -> None:
    """Detect negative, missing and zero shipment weights."""
    flags = quality_flags(sample_shipments)

    assert flags["negative_weight"].sum() == 1
    assert flags["missing_weight"].sum() == 1
    assert flags["zero_weight"].sum() == 1


@pytest.mark.unit
def test_missing_market_index(sample_shipments: pd.DataFrame) -> None:
    """Identify missing market information."""
    flags = quality_flags(sample_shipments)

    assert flags["missing_market"].sum() == 1


@pytest.mark.unit
def test_affected_rows_not_double_counted(
    sample_shipments: pd.DataFrame,
) -> None:
    """Count records with multiple quality issues only once."""
    flags = quality_flags(sample_shipments)

    assert flags.sum().sum() == 4
    assert flags.any(axis=1).sum() == 3


@pytest.mark.unit
def test_invalid_distance(sample_shipments: pd.DataFrame) -> None:
    """Detect non-positive shipment distances."""
    sample_shipments.loc[0, "distance"] = -100.0
    sample_shipments.loc[1, "distance"] = 0.0

    flags = quality_flags(sample_shipments)

    assert flags["invalid_distance"].sum() == 2


@pytest.mark.unit
def test_invalid_market_and_quote(sample_shipments: pd.DataFrame) -> None:
    """Identify non-positive market and quotation signals."""
    sample_shipments.loc[0, "market_index"] = -1.0
    sample_shipments.loc[1, "quote_signal"] = 0.0

    flags = quality_flags(sample_shipments)

    assert flags["invalid_market"].sum() == 1
    assert flags["invalid_quote"].sum() == 1


@pytest.mark.unit
def test_monthly_quality_percentages(
    sample_shipments: pd.DataFrame,
) -> None:
    """Verify monthly issue percentages."""
    results = monthly_quality(sample_shipments)

    assert results.loc["2025-01", "any_issue_pct"] == pytest.approx(50.0)
    assert results.loc["2025-02", "any_issue_pct"] == pytest.approx(100.0)


@pytest.mark.unit
def test_duplicate_shipment_detection(
    sample_shipments: pd.DataFrame,
) -> None:
    """Detect duplicated freight information under a different ID."""
    duplicate = sample_shipments.iloc[[0]].copy()
    duplicate["load_id"] = "TR-000005"

    combined = pd.concat(
        [sample_shipments, duplicate],
        ignore_index=True,
    )

    results = duplicate_profile(combined)

    assert results["duplicate_ids"] == 0
    assert results["duplicate_features"] == 1
    assert results["duplicate_shipment_keys"] == 1


@pytest.mark.unit
def test_haversine_distance(sample_shipments: pd.DataFrame) -> None:
    """Verify approximately one degree of longitude at the equator."""
    distances = haversine_distance(sample_shipments)

    assert distances.iloc[0] == pytest.approx(69.09, abs=0.1)


@pytest.mark.unit
def test_identical_coordinates(sample_shipments: pd.DataFrame) -> None:
    """Return zero distance for identical coordinates."""
    sample_shipments.loc[0, "delivery_lon"] = 0.0

    distances = haversine_distance(sample_shipments)

    assert distances.iloc[0] == pytest.approx(0.0)


@pytest.mark.unit
def test_geographic_anomalies(sample_shipments: pd.DataFrame) -> None:
    """Detect distances inconsistent with coordinate-based estimates."""
    sample_shipments.loc[0, "distance"] = 20.0
    sample_shipments.loc[1, "distance"] = 200.0

    results = geographic_profile(sample_shipments)

    assert results.loc[0, "below_straight_line"]
    assert results.loc[1, "above_twice_straight_line"]


@pytest.mark.unit
def test_coordinate_consistency(sample_shipments: pd.DataFrame) -> None:
    """Identify cities associated with conflicting coordinates."""
    original = coordinate_consistency(sample_shipments)

    assert original.max() == 1

    sample_shipments.loc[0, "pickup_lat"] = 10.0

    modified = coordinate_consistency(sample_shipments)

    assert modified["A"] == 2


@pytest.mark.unit
def test_unseen_locations(sample_shipments: pd.DataFrame) -> None:
    """Detect unfamiliar cities and directional routes."""
    validation = pd.DataFrame(
        {
            "pickup": ["A", "B", "C"],
            "delivery": ["B", "A", "A"],
        }
    )

    results = unseen_location_profile(
        sample_shipments,
        validation,
    )

    assert results["unseen_cities"] == ["C"]
    assert results["unseen_city_loads"] == 1
    assert results["unseen_route_loads"] == 1
    assert results["unseen_city_pct"] == pytest.approx(100 / 3)


@pytest.mark.unit
def test_pricing_excludes_future_records(
    sample_shipments: pd.DataFrame,
) -> None:
    """Prevent future target values entering exploratory pricing analysis."""
    results = pricing_profile(
        sample_shipments,
        cutoff="2025-02-01",
    )

    assert len(results) == 2
    assert results["load_id"].tolist() == ["TR-000001", "TR-000002"]


@pytest.mark.unit
def test_rate_per_mile(sample_shipments: pd.DataFrame) -> None:
    """Verify freight rate-per-mile calculation."""
    results = pricing_profile(
        sample_shipments,
        cutoff="2025-03-01",
    )

    assert results.loc[0, "rate_per_mile"] == pytest.approx(2.0)


@pytest.mark.unit
def test_quality_checks_preserve_original_data(
    sample_shipments: pd.DataFrame,
) -> None:
    """Ensure diagnostic functions do not modify source records."""
    original = sample_shipments.copy(deep=True)

    quality_flags(sample_shipments)
    duplicate_profile(sample_shipments)
    geographic_profile(sample_shipments)
    monthly_quality(sample_shipments)
    pricing_profile(sample_shipments, cutoff="2025-02-01")

    pd.testing.assert_frame_equal(sample_shipments, original)
