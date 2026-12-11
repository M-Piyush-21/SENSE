"""Configuration constants and relative path resolution for the SENSE ML pipeline."""

from pathlib import Path

# Project root resolved dynamically relative to this file
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Raw dataset directory (read-only; never modify or overwrite)
DATASET_DIR: Path = PROJECT_ROOT / "occupancy+detection"
TRAIN_FILE: Path = DATASET_DIR / "datatraining.txt"
TEST1_FILE: Path = DATASET_DIR / "datatest.txt"
TEST2_FILE: Path = DATASET_DIR / "datatest2.txt"

# Artifacts directories
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
METRICS_DIR: Path = ARTIFACTS_DIR / "metrics"
ANALYTICS_DIR: Path = ARTIFACTS_DIR / "analytics"
CHARTS_DIR: Path = ARTIFACTS_DIR / "charts"
FEEDBACK_DIR: Path = ARTIFACTS_DIR / "feedback"
FEEDBACK_FILE: Path = FEEDBACK_DIR / "verified_feedback.jsonl"

# Notebooks directory
NOTEBOOKS_DIR: Path = PROJECT_ROOT / "notebooks"

# Feature and target definitions
FEATURE_COLUMNS: list[str] = [
    "Temperature",
    "Humidity",
    "Light",
    "CO2",
    "HumidityRatio",
]
TARGET_COLUMN: str = "Occupancy"
TIMESTAMP_COLUMN: str = "date"
EXPECTED_COLUMNS: list[str] = [TIMESTAMP_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]

# Valid physical sensor bounds for classroom/indoor environmental validation
SENSOR_VALID_BOUNDS: dict[str, tuple[float, float]] = {
    "Temperature": (-10.0, 60.0),      # Celsius
    "Humidity": (0.0, 100.0),          # Relative humidity %
    "Light": (0.0, 20000.0),           # Lux
    "CO2": (250.0, 10000.0),           # ppm (ambient ~400 ppm)
    "HumidityRatio": (0.0, 0.05),      # kg water / kg dry air
}

# Reproducibility seed
RANDOM_STATE: int = 42

# Dataset metadata & attribution
DATASET_ATTRIBUTION: dict[str, str] = {
    "title": "Occupancy Detection",
    "creator": "Luis Candanedo",
    "year": "2016",
    "repository": "UCI Machine Learning Repository",
    "doi": "https://doi.org/10.24432/C5X01N",
    "url": "https://archive.ics.uci.edu/dataset/357/occupancy+detection",
    "license": "CC BY 4.0",
    "citation": "Candanedo, L. (2016). Occupancy Detection. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N",
    "environment_note": (
        "Original dataset was collected in an office environment using environmental sensors "
        "with ground-truth labels derived from timestamped photographs. SENSE uses it strictly "
        "as a proxy for classroom occupancy detection; real classroom deployment requires "
        "site-specific validation. Proposed deployment is 100% camera-free."
    ),
}


def ensure_artifact_dirs() -> None:
    """Create all output artifact directories if they do not exist."""
    for d in (MODELS_DIR, METRICS_DIR, ANALYTICS_DIR, CHARTS_DIR, FEEDBACK_DIR, NOTEBOOKS_DIR):
        d.mkdir(parents=True, exist_ok=True)

