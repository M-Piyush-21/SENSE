"""Reproducible data loading, validation, psychrometric helpers, and preprocessing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from ml.config import (
    EXPECTED_COLUMNS,
    FEATURE_COLUMNS,
    SENSOR_VALID_BOUNDS,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
)


@dataclass
class DatasetQualityReport:
    """Summary of data validation and quality checks for a single split."""

    name: str
    rows: int
    columns: list[str]
    missing_values: dict[str, int]
    duplicate_sensor_rows: int
    duplicate_timestamps: int
    invalid_sensor_counts: dict[str, int]
    is_chronological: bool
    start_time: str
    end_time: str
    occupancy_counts: dict[str, int]
    occupancy_rate_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "rows": self.rows,
            "columns": self.columns,
            "missing_values": self.missing_values,
            "duplicate_sensor_rows": self.duplicate_sensor_rows,
            "duplicate_timestamps": self.duplicate_timestamps,
            "invalid_sensor_counts": self.invalid_sensor_counts,
            "is_chronological": self.is_chronological,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "occupancy_counts": self.occupancy_counts,
            "occupancy_rate_pct": self.occupancy_rate_pct,
        }


def compute_humidity_ratio(
    temperature_c: float,
    relative_humidity_pct: float,
    pressure_kpa: float = 101.325,
) -> float:
    """Compute HumidityRatio (kg water vapor / kg dry air) via ASHRAE Magnus-Tetens formula.

    Assumes standard sea-level atmospheric pressure (101.325 kPa) unless specified.
    """
    es_kpa = 0.61078 * math.exp((17.27 * temperature_c) / (temperature_c + 237.3))
    ea_kpa = (relative_humidity_pct / 100.0) * es_kpa
    if ea_kpa >= pressure_kpa:
        raise ValueError("Partial vapor pressure exceeds atmospheric pressure.")
    return 0.62198 * ea_kpa / (pressure_kpa - ea_kpa)


def load_occupancy_dataset(file_path: Path) -> pd.DataFrame:
    """Load a UCI Occupancy Detection CSV/TXT file, validate schema, and sort chronologically.

    The raw files contain a leading row-ID column not listed in the 7-column header.
    Pandas reads that leading column as the DataFrame index; we preserve the raw file
    untouched, convert timestamps, validate columns, and sort by timestamp.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    df = pd.read_csv(file_path)

    # Validate required columns
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns in {file_path.name}: {missing_cols}")

    # Keep only expected columns in deterministic order (drop implicit index ID)
    df = df[EXPECTED_COLUMNS].copy()

    # Convert timestamp and numeric types
    df[TIMESTAMP_COLUMN] = pd.to_datetime(df[TIMESTAMP_COLUMN], errors="raise")
    for col in FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="raise")
    df[TARGET_COLUMN] = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(int)

    # Validate binary target
    unique_targets = set(df[TARGET_COLUMN].unique())
    if not unique_targets.issubset({0, 1}):
        raise ValueError(f"Unexpected target values in {file_path.name}: {unique_targets}")

    # Sort chronologically without dropping repeated consecutive sensor readings
    df = df.sort_values(TIMESTAMP_COLUMN, kind="mergesort").reset_index(drop=True)
    return df


def inspect_dataset_quality(df: pd.DataFrame, name: str) -> DatasetQualityReport:
    """Inspect missing values, duplicates, bounds, chronology, and target balance."""
    missing_values = {col: int(df[col].isna().sum()) for col in df.columns}
    duplicate_sensor_rows = int(df.duplicated(subset=FEATURE_COLUMNS).sum())
    duplicate_timestamps = int(df.duplicated(subset=[TIMESTAMP_COLUMN]).sum())

    invalid_sensor_counts: dict[str, int] = {}
    for col, (low, high) in SENSOR_VALID_BOUNDS.items():
        invalid = int(((df[col] < low) | (df[col] > high) | df[col].isna()).sum())
        invalid_sensor_counts[col] = invalid

    is_chronological = bool(df[TIMESTAMP_COLUMN].is_monotonic_increasing)
    counts = df[TARGET_COLUMN].value_counts().to_dict()
    occ_0 = int(counts.get(0, 0))
    occ_1 = int(counts.get(1, 0))
    occ_rate = round((occ_1 / len(df)) * 100.0, 2) if len(df) > 0 else 0.0

    return DatasetQualityReport(
        name=name,
        rows=int(len(df)),
        columns=list(df.columns),
        missing_values=missing_values,
        duplicate_sensor_rows=duplicate_sensor_rows,
        duplicate_timestamps=duplicate_timestamps,
        invalid_sensor_counts=invalid_sensor_counts,
        is_chronological=is_chronological,
        start_time=df[TIMESTAMP_COLUMN].iloc[0].isoformat(),
        end_time=df[TIMESTAMP_COLUMN].iloc[-1].isoformat(),
        occupancy_counts={"0": occ_0, "1": occ_1},
        occupancy_rate_pct=occ_rate,
    )


def extract_features_and_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return X (5 environmental features in canonical order) and y (Occupancy)."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y


def fit_training_scaler(X_train: pd.DataFrame) -> StandardScaler:
    """Fit StandardScaler exclusively on training features to prevent data leakage."""
    scaler = StandardScaler()
    scaler.fit(X_train[FEATURE_COLUMNS])
    return scaler


def compute_training_feature_bounds(X_train: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Compute min, max, mean, std, p01, and p99 on training data for OOD warnings."""
    bounds: dict[str, dict[str, float]] = {}
    for col in FEATURE_COLUMNS:
        series = X_train[col]
        bounds[col] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "mean": float(series.mean()),
            "std": float(series.std(ddof=0)),
            "p01": float(series.quantile(0.01)),
            "p99": float(series.quantile(0.99)),
        }
    return bounds


def validate_sensor_reading(
    reading: dict[str, Any],
    training_bounds: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Validate a single sensor reading for missing, invalid, or out-of-distribution values.

    Returns a dictionary with:
    - valid: bool (False if missing, NaN/Inf, or physically invalid)
    - errors: list[str]
    - warnings: list[str] (e.g., out-of-distribution relative to training range)
    - cleaned_features: dict[str, float] | None
    """
    errors: list[str] = []
    warnings: list[str] = []
    cleaned: dict[str, float] = {}

    for col in FEATURE_COLUMNS:
        val = reading.get(col)
        if val is None:
            errors.append(f"Missing sensor reading: {col}")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            errors.append(f"Non-numeric sensor reading for {col}: {val}")
            continue

        if math.isnan(fval) or math.isinf(fval):
            errors.append(f"Invalid non-finite sensor reading for {col}: {val}")
            continue

        low, high = SENSOR_VALID_BOUNDS[col]
        if fval < low or fval > high:
            errors.append(
                f"{col}={fval} is outside valid physical sensor bounds [{low}, {high}]."
            )
            continue

        cleaned[col] = fval

        if training_bounds and col in training_bounds:
            tmin = training_bounds[col]["min"]
            tmax = training_bounds[col]["max"]
            if fval < tmin or fval > tmax:
                warnings.append(
                    f"{col}={fval:.4g} is outside training range [{tmin:.4g}, {tmax:.4g}] (out-of-distribution)."
                )

    is_valid = len(errors) == 0 and len(cleaned) == len(FEATURE_COLUMNS)
    return {
        "valid": is_valid,
        "errors": errors,
        "warnings": warnings,
        "cleaned_features": cleaned if is_valid else None,
    }

