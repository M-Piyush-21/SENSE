"""Analytics service serving precomputed EDA, evaluation metrics, and dataset samples."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class AnalyticsService:
    """Loads precomputed JSON analytics and evaluation artifacts."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.analytics_dir = artifacts_dir / "analytics"
        self.metrics_dir = artifacts_dir / "metrics"

    def _read_json(self, path: Path) -> Any:
        if not path.exists():
            raise FileNotFoundError(f"Artifact file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def get_eda_overview(self) -> dict[str, Any]:
        return self._read_json(self.analytics_dir / "eda_overview.json")

    def get_correlations(self) -> dict[str, Any]:
        return self._read_json(self.analytics_dir / "correlations.json")

    def get_timeseries(self, split: str = "train") -> list[dict[str, Any]]:
        data = self._read_json(self.analytics_dir / "timeseries.json")
        if split not in data:
            raise KeyError(f"Unknown dataset split '{split}'. Available: {list(data.keys())}")
        return data[split]

    def get_simulation_samples(self) -> list[dict[str, Any]]:
        return self._read_json(self.analytics_dir / "simulation_samples.json")

    def get_evaluation_results(self) -> dict[str, Any]:
        return self._read_json(self.metrics_dir / "evaluation_results.json")

