"""Pydantic request and response schemas for SENSE API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field


ModelKey = Literal[
    "logistic_regression",
    "knn_unscaled",
    "knn_scaled",
    "decision_tree",
]


class SensorReadingInput(BaseModel):
    """Environmental sensor reading input. HumidityRatio is optional and derived if omitted."""

    Temperature: float = Field(..., description="Temperature in Celsius")
    Humidity: float = Field(..., description="Relative humidity in %")
    Light: float = Field(..., description="Light intensity in lux")
    CO2: float = Field(..., description="CO2 concentration in ppm")
    HumidityRatio: float | None = Field(
        default=None,
        description="Humidity ratio (kg water/kg dry air). Computed via ASHRAE psychrometrics if omitted.",
    )
    model_name: ModelKey = Field(
        default="logistic_regression",
        description="Classifier to use for prediction.",
    )


class BatchPredictRequest(BaseModel):
    readings: list[SensorReadingInput] = Field(..., min_length=1, max_length=500)
    model_name: ModelKey = Field(default="logistic_regression")


class ApplianceRecommendation(BaseModel):
    lighting: str
    hvac: str
    controller_mode: str
    reason: str
    safety_note: str


class PredictionResponse(BaseModel):
    prediction: int
    occupancy_status: str
    probability: float | None
    selected_model: str
    humidity_ratio_used: float
    humidity_ratio_derived: bool
    validation_status: str
    warnings: list[str]
    uncertain: bool
    appliance_recommendation: ApplianceRecommendation
    explanation: str


class AgentComparisonResponse(BaseModel):
    reflex_agent: dict[str, Any]
    learning_agent: dict[str, Any]
    agents_agree: bool
    difference_explanation: str
    appliance_recommendation: ApplianceRecommendation
    validation_warnings: list[str]


class ControllerStateInput(BaseModel):
    """Simulated state machine input for the intelligent classroom appliance controller."""

    mode: Literal["auto", "manual"] = "auto"
    manual_lights_on: bool = True
    manual_hvac_on: bool = True
    predicted_occupancy: int = Field(..., ge=0, le=1)
    probability: float | None = Field(default=None, ge=0.0, le=1.0)
    sensor_valid: bool = True
    continuous_vacant_seconds: int = Field(default=0, ge=0)
    vacancy_delay_seconds: int = Field(default=300, ge=0, le=3600)
    seconds_since_ac_off: int = Field(default=600, ge=0)
    ac_min_restart_seconds: int = Field(default=300, ge=0, le=3600)
    previous_lights_on: bool = True
    previous_hvac_on: bool = True


class ControllerDecisionResponse(BaseModel):
    lights_on: bool
    hvac_on: bool
    controller_state: str
    mode: str
    manual_override_active: bool
    automatic_shutdown_disabled: bool
    vacancy_delay_remaining_seconds: int
    ac_restart_locked: bool
    reason: str
    safety_disclaimer: str


class EnergyAssumptionsInput(BaseModel):
    classrooms: int = Field(default=10, ge=1, le=500)
    lights_per_room: int = Field(default=10, ge=0, le=100)
    watts_per_light: float = Field(default=20.0, ge=0, le=500)
    acs_per_room: int = Field(default=2, ge=0, le=20)
    watts_per_ac: float = Field(default=1500.0, ge=0, le=10000)
    avoidable_hours_per_day: float = Field(default=3.0, ge=0, le=24)
    operating_days_per_month: int = Field(default=26, ge=1, le=31)
    tariff_inr_per_kwh: float = Field(default=10.0, ge=0, le=100)
    ac_duty_cycle: float = Field(default=1.0, gt=0.0, le=1.0)
    dataset_split: Literal["train", "test1", "test2"] = "test2"
    vacancy_delay_seconds: int = Field(default=300, ge=0, le=1800)


class VerifiedFeedbackInput(BaseModel):
    Temperature: float
    Humidity: float
    Light: float
    CO2: float
    HumidityRatio: float | None = None
    verified_occupancy: int = Field(..., ge=0, le=1)
    retrain: bool = False

