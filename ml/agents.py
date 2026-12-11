"""AI Agent implementations for SENSE (FDS-CO1): Simple Reflex Agent & Learning Agent."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline

from ml.config import FEATURE_COLUMNS, FEEDBACK_FILE


@dataclass
class AgentDecision:
    """Structured decision output from an occupancy agent."""

    prediction: int
    status: str
    confidence_or_probability: float | None
    rule_or_explanation: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction,
            "status": self.status,
            "probability": self.confidence_or_probability,
            "explanation": self.rule_or_explanation,
        }


class SimpleReflexAgent:
    """Rule-based Simple Reflex Agent using fixed training-derived thresholds.

    Rules (derived from datatraining.txt percentiles, frozen before test evaluation):
    - Unoccupied 75th percentile Light = 0.0 lux; 95th = 250.9 lux; Occupied median = 454.0 lux.
    - Unoccupied 75th percentile CO2 = 464.5 ppm; 95th = 755.0 ppm; Occupied median = 944.0 ppm.
    Rule 1: Light > 350.0 lux -> Occupied (indoor lighting / bright daylight proxy)
    Rule 2: CO2 > 750.0 ppm -> Occupied (elevated human respiration proxy)
    Default: Unoccupied
    """

    def __init__(self, light_threshold: float = 350.0, co2_threshold: float = 750.0) -> None:
        self.light_threshold = light_threshold
        self.co2_threshold = co2_threshold

    def predict_one(self, reading: dict[str, float]) -> AgentDecision:
        light = float(reading["Light"])
        co2 = float(reading["CO2"])

        light_hit = light > self.light_threshold
        co2_hit = co2 > self.co2_threshold

        if light_hit and co2_hit:
            return AgentDecision(
                prediction=1,
                status="Occupied",
                confidence_or_probability=None,
                rule_or_explanation=(
                    f"Rule 1 & 2 triggered: Light ({light:.1f} lux > {self.light_threshold:.1f}) "
                    f"AND CO2 ({co2:.1f} ppm > {self.co2_threshold:.1f})."
                ),
            )
        if light_hit:
            return AgentDecision(
                prediction=1,
                status="Occupied",
                confidence_or_probability=None,
                rule_or_explanation=(
                    f"Rule 1 triggered: Light ({light:.1f} lux > {self.light_threshold:.1f})."
                ),
            )
        if co2_hit:
            return AgentDecision(
                prediction=1,
                status="Occupied",
                confidence_or_probability=None,
                rule_or_explanation=(
                    f"Rule 2 triggered: CO2 ({co2:.1f} ppm > {self.co2_threshold:.1f})."
                ),
            )
        return AgentDecision(
            prediction=0,
            status="Unoccupied",
            confidence_or_probability=None,
            rule_or_explanation=(
                f"Default rule: Light ({light:.1f} <= {self.light_threshold:.1f}) "
                f"and CO2 ({co2:.1f} <= {self.co2_threshold:.1f})."
            ),
        )

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        preds = [
            1 if (row["Light"] > self.light_threshold or row["CO2"] > self.co2_threshold) else 0
            for _, row in X.iterrows()
        ]
        return np.array(preds, dtype=int)


class LearningAgent:
    """Learning Agent with Performance Element, Critic, Problem Generator, and Learning Element."""

    def __init__(
        self,
        pipeline: Pipeline,
        model_name: str = "logistic_regression",
        uncertainty_band: tuple[float, float] = (0.35, 0.65),
        feedback_path: Path = FEEDBACK_FILE,
    ) -> None:
        self.performance_element = pipeline
        self.model_name = model_name
        self.uncertainty_band = uncertainty_band
        self.feedback_path = feedback_path

    def predict_one(self, reading: dict[str, float]) -> dict[str, Any]:
        """Performance element: predict occupancy and probability; Problem generator flags uncertainty."""
        df = pd.DataFrame([[reading[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)
        pred = int(self.performance_element.predict(df)[0])
        prob: float | None = None
        if hasattr(self.performance_element, "predict_proba"):
            prob = float(self.performance_element.predict_proba(df)[0][1])

        low, high = self.uncertainty_band
        is_uncertain = prob is not None and (low <= prob <= high)

        if prob is not None:
            explanation = (
                f"Learning Agent ({self.model_name}) estimated P(Occupied) = {prob:.3f}. "
                + (
                    "Case falls in uncertainty band [0.35, 0.65]; flagged by Problem Generator for verified feedback."
                    if is_uncertain
                    else "High-confidence multi-sensor classification."
                )
            )
        else:
            explanation = f"Learning Agent ({self.model_name}) classified room as {'Occupied' if pred == 1 else 'Unoccupied'}."

        return {
            "prediction": pred,
            "status": "Occupied" if pred == 1 else "Unoccupied",
            "probability": round(prob, 4) if prob is not None else None,
            "uncertain": is_uncertain,
            "explanation": explanation,
        }

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.performance_element.predict(X[FEATURE_COLUMNS])

    def critic_evaluate(self, reading: dict[str, float], verified_label: int) -> dict[str, Any]:
        """Critic component: compare performance element prediction against verified ground truth."""
        result = self.predict_one(reading)
        pred = result["prediction"]
        correct = pred == int(verified_label)
        if correct:
            outcome = "Correct prediction"
        elif pred == 0 and verified_label == 1:
            outcome = "False Negative (missed occupancy — comfort/safety risk)"
        else:
            outcome = "False Positive (false occupancy — energy waste)"
        return {
            "predicted": pred,
            "verified_label": int(verified_label),
            "correct": correct,
            "outcome": outcome,
            "probability": result["probability"],
        }

    def record_verified_feedback(
        self,
        reading: dict[str, float],
        verified_label: int,
    ) -> dict[str, Any]:
        """Store anonymized verified feedback separately from original raw datasets."""
        if verified_label not in (0, 1):
            raise ValueError("verified_label must be 0 or 1.")

        critic_report = self.critic_evaluate(reading, verified_label)
        entry = {
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "features": {col: float(reading[col]) for col in FEATURE_COLUMNS},
            "verified_occupancy": int(verified_label),
            "model_prediction": critic_report["predicted"],
            "model_probability": critic_report["probability"],
            "outcome": critic_report["outcome"],
        }
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        with self.feedback_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        return entry

    def load_verified_feedback(self) -> list[dict[str, Any]]:
        """Read all stored anonymized verified feedback records."""
        if not self.feedback_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.feedback_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        return records

    def controlled_retrain(
        self,
        X_train_base: pd.DataFrame,
        y_train_base: pd.Series,
    ) -> dict[str, Any]:
        """Learning element: retrain a fresh clone using training data + verified feedback only.

        Never touches datatest.txt or datatest2.txt, and never retrains on unverified predictions.
        """
        feedback_records = self.load_verified_feedback()
        if not feedback_records:
            return {
                "retrained": False,
                "feedback_count": 0,
                "message": "No verified feedback records available; base model retained.",
            }

        fb_X = pd.DataFrame(
            [[rec["features"][col] for col in FEATURE_COLUMNS] for rec in feedback_records],
            columns=FEATURE_COLUMNS,
        )
        fb_y = pd.Series([rec["verified_occupancy"] for rec in feedback_records], dtype=int)

        X_combined = pd.concat([X_train_base[FEATURE_COLUMNS], fb_X], ignore_index=True)
        y_combined = pd.concat([y_train_base.reset_index(drop=True), fb_y], ignore_index=True)

        retrained_pipe = clone(self.performance_element)
        retrained_pipe.fit(X_combined, y_combined)
        self.performance_element = retrained_pipe

        return {
            "retrained": True,
            "base_training_rows": int(len(X_train_base)),
            "feedback_count": int(len(feedback_records)),
            "total_training_rows": int(len(X_combined)),
            "message": "Learning element retrained on base training data + verified feedback.",
        }

