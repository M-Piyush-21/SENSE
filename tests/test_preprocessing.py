"""Tests for dataset loading, validation, feature ordering, and preprocessing."""

from __future__ import annotations

import math
import pandas as pd
import pytest

from ml.config import FEATURE_COLUMNS, TEST1_FILE, TEST2_FILE, TRAIN_FILE
from ml.preprocessing import (
    compute_humidity_ratio,
    extract_features_and_target,
    fit_training_scaler,
    inspect_dataset_quality,
    load_occupancy_dataset,
    validate_sensor_reading,
)


def test_dataset_loading_and_dimensions() -> None:
    train_df = load_occupancy_dataset(TRAIN_FILE)
    test1_df = load_occupancy_dataset(TEST1_FILE)
    test2_df = load_occupancy_dataset(TEST2_FILE)

    assert len(train_df) == 8143
    assert len(test1_df) == 2665
    assert len(test2_df) == 9752
    assert list(train_df.columns) == ["date", *FEATURE_COLUMNS, "Occupancy"]
    assert train_df["date"].is_monotonic_increasing


def test_missing_columns_raises(tmp_path) -> None:
    bad_file = tmp_path / "bad.txt"
    bad_file.write_text('"date","Temperature","Humidity"\n"2015-02-04 17:51:00",23.1,27.2\n')
    with pytest.raises(ValueError, match="Missing required columns"):
        load_occupancy_dataset(bad_file)


def test_quality_report_no_missing_values() -> None:
    train_df = load_occupancy_dataset(TRAIN_FILE)
    report = inspect_dataset_quality(train_df, "train")
    assert sum(report.missing_values.values()) == 0
    assert report.is_chronological is True


def test_feature_ordering_and_scaler() -> None:
    train_df = load_occupancy_dataset(TRAIN_FILE)
    X_train, y_train = extract_features_and_target(train_df)
    assert list(X_train.columns) == FEATURE_COLUMNS
    assert set(y_train.unique()) == {0, 1}

    scaler = fit_training_scaler(X_train)
    scaled = scaler.transform(X_train)
    assert scaled.shape == (8143, 5)
    assert abs(float(scaled.mean())) < 1e-9


def test_humidity_ratio_computation() -> None:
    hr = compute_humidity_ratio(23.18, 27.272)
    assert math.isclose(hr, 0.004793, rel_tol=0.01)


def test_sensor_validation_missing_and_invalid() -> None:
    missing = validate_sensor_reading({"Temperature": 22.0, "Humidity": 30.0})
    assert missing["valid"] is False
    assert any("Missing sensor reading" in e for e in missing["errors"])

    invalid = validate_sensor_reading({
        "Temperature": 150.0,
        "Humidity": -5.0,
        "Light": 400.0,
        "CO2": 600.0,
        "HumidityRatio": 0.004,
    })
    assert invalid["valid"] is False
    assert len(invalid["errors"]) >= 2

