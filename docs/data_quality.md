# Data Quality Assessment

## 1. Objective

Assess the structural integrity, completeness and consistency of the
supplied freight datasets before feature engineering and model training.

## 2. Dataset Overview

| Dataset | Rows | Columns | Period |
|---|---:|---:|---|
| Development | 48,000 | 14 | January–October 2025 |
| Validation | 12,000 | 13 | November–December 2025 |
| Prediction template | 12,000 | 2 | N/A |
| December inputs | 31 | 7 | December 2025 |

## 3. Data Integrity

All four original datasets passed SHA-256 integrity verification.

Automated validation confirmed:

- Expected row counts and column ordering.
- Unique and complete load identifiers.
- No identifier overlap between development and validation.
- Exact validation and prediction template identifier alignment.
- Complete calendar coverage.
- Availability of the target exclusively in development data.
- Consistency of the fixed December shipment inputs.

## 4. Data Quality Findings

| Issue | Development | Validation |
|---|---:|---:|
| Missing weight | 300 | 165 |
| Negative weight | 292 | 145 |
| Missing market index | 374 | 249 |
| Non-positive distance | 0 | 0 |
| Non-positive quote signal | 0 | 0 |
| Duplicate shipment keys | 0 | 0 |
| Records with identified input quality issues | 962 | 554 |

Repeated shipment keys were evaluated using pickup, delivery, date,
equipment, distance and weight.

The proportion of records affected by identified input quality issues
increased from 2.00% in development to 4.62% in validation.

### 4.1 Shipment Weight

Negative shipment weights were detected across all equipment categories.
Their magnitudes resemble plausible shipment weights, although the cause
of the negative signs remains unconfirmed.

Alternative treatment strategies will be evaluated using historical
validation data before selecting a final approach.

### 4.2 Missing Market Information

Market index missingness increased from 0.78% in development to 2.08%
in validation.

The mean market index decreased from approximately 1.0834 to 0.9269,
indicating a distribution difference between the two periods.

### 4.3 Geographic Consistency

All observed cities were associated with consistent coordinate pairs.

No reported shipment distance was shorter than its estimated
great-circle distance.

A total of 38 observations exceeded twice their estimated great-circle
distance. Of these, 36 had a reported distance of exactly 70 miles,
suggesting a possible minimum-distance convention.

These observations were retained pending further investigation.

### 4.4 Geographic Generalization

The development dataset contains 64 unique cities, while the validation
dataset contains 72.

Eight previously unseen cities were identified:

- Allentown
- Charlotte
- Chicago
- Jackson
- Knoxville
- Laredo
- Norfolk
- San Diego

Approximately 12.06% of validation shipments involve unseen cities,
while 12.18% involve previously unseen directional routes.

This motivates evaluating model performance on unfamiliar routes.

### 4.5 Pricing Anomalies

Exploratory target analysis was restricted to January–August 2025
to preserve September–October for potential internal holdout evaluation.

| Metric | Posted Rate | Rate per Mile |
|---|---:|---:|
| Minimum | 57.22 | 0.334 |
| Median | 2,026.04 | 2.141 |
| 99th percentile | 5,968.61 | 3.161 |
| Maximum | 25,533.00 | 14.125 |

Extreme pricing observations require further investigation before
determining whether treatment is justified.

## 5. Data Handling Policy

- Preserve original assessment datasets.
- Evaluate cleaning strategies through out-of-time validation.
- Fit learned preprocessing transformations exclusively on training data.
- Preserve every validation load identifier.
- Investigate extreme observations before exclusion or modification.
- Evaluate the availability and reliability of potentially
  leakage-prone features.

## 6. Reproduction

Run the following commands from the project root.

    uv run --locked python scripts/check_integrity.py
    uv run --locked python scripts/validate_data.py
    uv run --locked python scripts/inspect_data.py
    uv run --locked python scripts/check_quality.py
    uv run --locked pytest -q

## 7. Current Status

Data ingestion, structural validation and initial quality assessment
are complete.

All original records remain preserved. Cleaning, feature engineering
and model selection will be evaluated in subsequent experiments.