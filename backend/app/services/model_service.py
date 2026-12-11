"""Model loading, inference, agent comparison, and verified feedback service."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from backend.app.schemas import (
    AgentComparisonResponse,
    PredictionResponse,
    SensorReadingInput,
    VerifiedFeedbackInput,
)
from backend.app.services.controller_service import recommend_appliances_for_prediction
from ml.agents import LearningAgent, SimpleReflexAgent
from ml.config import FEATURE_COLUMNS, TRAIN_FILE
from ml.preprocessing import (
    compute_humidity_ratio,
    extract_features_and_target,
    load_occupancy_dataset,
    validate_sensor_reading,
)

MODEL_KEYS = [
    "logistic_regression",
    "knn_unscaled",
    "knn_scaled",
    "decision_tree",
]


class ModelRegistry:
    """Loads and manages trained sklearn pipelines, metadata, and AI agents."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.artifacts_dir = artifacts_dir
        self.models: dict[str, Pipeline] = {}
        self.metadata: dict[str, Any] = {}
        self.training_bounds: dict[str, dict[str, float]] = {}
        self.reflex_agent = SimpleReflexAgent(light_threshold=350.0, co2_threshold=750.0)
        self.learning_agent: LearningAgent | None = None
        self.loaded = False

    def load(self) -> None:
        models_dir = self.artifacts_dir / "models"
        metrics_dir = self.artifacts_dir / "metrics"
        feedback_file = (
            Path("/tmp/sense_feedback/verified_feedback.jsonl")
            if os.environ.get("VERCEL")
            else self.artifacts_dir / "feedback" / "verified_feedback.jsonl"
        )

        meta_path = metrics_dir / "model_metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found at {meta_path}")
        self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        self.training_bounds = self.metadata.get("training_bounds", {})

        for key in MODEL_KEYS:
            model_path = models_dir / f"{key}.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Model artifact not found at {model_path}")
            self.models[key] = joblib.load(model_path)

        thresholds = self.metadata.get("reflex_agent_thresholds", {})
        self.reflex_agent = SimpleReflexAgent(
            light_threshold=float(thresholds.get("light_lux", 350.0)),
            co2_threshold=float(thresholds.get("co2_ppm", 750.0)),
        )
        default_key = self.metadata.get("selected_deployment_model", "logistic_regression")
        self.learning_agent = LearningAgent(
            pipeline=self.models[default_key],
            model_name=default_key,
            feedback_path=feedback_file,
        )
        self.loaded = True

    def get_pipeline(self, model_name: str) -> Pipeline:
        if model_name not in self.models:
            raise KeyError(f"Unknown model '{model_name}'. Available: {list(self.models.keys())}")
        return self.models[model_name]

    def _prepare_reading(self, payload: SensorReadingInput) -> tuple[dict[str, float], bool, list[str]]:
        derived = False
        hr = payload.HumidityRatio
        if hr is None:
            hr = compute_humidity_ratio(payload.Temperature, payload.Humidity)
            derived = True

        raw_dict = {
            "Temperature": payload.Temperature,
            "Humidity": payload.Humidity,
            "Light": payload.Light,
            "CO2": payload.CO2,
            "HumidityRatio": hr,
        }
        validation = validate_sensor_reading(raw_dict, self.training_bounds)
        if not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))

        assert validation["cleaned_features"] is not None
        return validation["cleaned_features"], derived, validation["warnings"]

    def predict(self, payload: SensorReadingInput) -> PredictionResponse:
        cleaned, hr_derived, warnings = self._prepare_reading(payload)
        pipe = self.get_pipeline(payload.model_name)

        X_df = pd.DataFrame([[cleaned[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        pred = int(pipe.predict(X_df)[0])
        prob: float | None = None
        if hasattr(pipe, "predict_proba"):
            prob = round(float(pipe.predict_proba(X_df)[0][1]), 4)

        uncertain = prob is not None and (0.35 <= prob <= 0.65)
        status = "Occupied" if pred == 1 else "Unoccupied"
        rec = recommend_appliances_for_prediction(
            prediction=pred,
            probability=prob,
            has_validation_warnings=len(warnings) > 0,
            sensor_valid=True,
        )

        explanation = (
            f"Model '{payload.model_name}' classified the room as {status}"
            + (f" with estimated occupancy probability {prob:.2%}." if prob is not None else ".")
        )
        if hr_derived:
            explanation += f" HumidityRatio ({cleaned['HumidityRatio']:.6f}) was derived from Temperature and Humidity."

        return PredictionResponse(
            prediction=pred,
            occupancy_status=status,
            probability=prob,
            selected_model=payload.model_name,
            humidity_ratio_used=round(cleaned["HumidityRatio"], 6),
            humidity_ratio_derived=hr_derived,
            validation_status="warning" if warnings else "valid",
            warnings=warnings,
            uncertain=uncertain,
            appliance_recommendation=rec,
            explanation=explanation,
        )

    def compare_agents(self, payload: SensorReadingInput) -> AgentComparisonResponse:
        if self.learning_agent is None:
            raise RuntimeError("Learning agent is not initialized.")

        cleaned, _, warnings = self._prepare_reading(payload)
        reflex_decision = self.reflex_agent.predict_one(cleaned).to_dict()
        learning_decision = self.learning_agent.predict_one(cleaned)
        agree = reflex_decision["prediction"] == learning_decision["prediction"]

        if agree:
            diff_text = (
                f"Both agents agree that the room is {learning_decision['status']}. "
                "The Learning Agent corroborates the Reflex thresholds using all 5 standardized features."
            )
        else:
            diff_text = (
                f"Agents disagree: Reflex Agent predicted {reflex_decision['status']} "
                f"based on a single-threshold rule, whereas Learning Agent predicted {learning_decision['status']} "
                f"(P={learning_decision['probability']}) using joint multi-sensor patterns (Temperature, Humidity, Light, CO2, HumidityRatio)."
            )

        rec = recommend_appliances_for_prediction(
            prediction=learning_decision["prediction"],
            probability=learning_decision["probability"],
            has_validation_warnings=len(warnings) > 0,
            sensor_valid=True,
        )

        return AgentComparisonResponse(
            reflex_agent=reflex_decision,
            learning_agent=learning_decision,
            agents_agree=agree,
            difference_explanation=diff_text,
            appliance_recommendation=rec,
            validation_warnings=warnings,
        )

    def record_feedback(self, payload: VerifiedFeedbackInput) -> dict[str, Any]:
        if self.learning_agent is None:
            raise RuntimeError("Learning agent is not initialized.")

        hr = payload.HumidityRatio
        if hr is None:
            hr = compute_humidity_ratio(payload.Temperature, payload.Humidity)

        reading = {
            "Temperature": payload.Temperature,
            "Humidity": payload.Humidity,
            "Light": payload.Light,
            "CO2": payload.CO2,
            "HumidityRatio": hr,
        }
        validation = validate_sensor_reading(reading, self.training_bounds)
        if not validation["valid"]:
            raise ValueError("; ".join(validation["errors"]))

        entry = self.learning_agent.record_verified_feedback(
            validation["cleaned_features"],  # type: ignore[arg-type]
            payload.verified_occupancy,
        )

        retrain_info: dict[str, Any] | None = None
        if payload.retrain:
            train_df = load_occupancy_dataset(TRAIN_FILE)
            X_train, y_train = extract_features_and_target(train_df)
            retrain_info = self.learning_agent.controlled_retrain(X_train, y_train)

        return {
            "recorded_feedback": entry,
            "total_feedback_count": len(self.learning_agent.load_verified_feedback()),
            "retrain_result": retrain_info,
        }

