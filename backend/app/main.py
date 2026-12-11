"""FastAPI application entrypoint for SENSE — Privacy-First Occupancy Intelligence."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.app.config import settings
from backend.app.schemas import (
    AgentComparisonResponse,
    BatchPredictRequest,
    ControllerDecisionResponse,
    ControllerStateInput,
    EnergyAssumptionsInput,
    PredictionResponse,
    SensorReadingInput,
    VerifiedFeedbackInput,
)
from backend.app.services.analytics_service import AnalyticsService
from backend.app.services.controller_service import evaluate_controller_state
from backend.app.services.energy_service import calculate_energy_savings
from backend.app.services.model_service import ModelRegistry

# Privacy-conscious logging: log operational status only, never personal identifiers
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("sense.api")

registry = ModelRegistry(settings.artifacts_path)
analytics = AnalyticsService(settings.artifacts_path)


@asynccontextmanager
async def lifespan(_: FastAPI):
    logger.info("Loading SENSE ML models and metadata from %s", settings.artifacts_path)
    registry.load()
    logger.info("Models loaded successfully: %s", list(registry.models.keys()))
    yield


app = FastAPI(
    title="SENSE — Privacy-First Occupancy Intelligence API",
    description=(
        "REST API for camera-free environmental occupancy prediction, AI agent comparison, "
        "simulated classroom appliance control, and energy savings estimation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

charts_dir = settings.artifacts_path / "charts"
if charts_dir.exists():
    app.mount("/api/charts", StaticFiles(directory=str(charts_dir)), name="charts")


@app.get("/health")
@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "healthy" if registry.loaded else "initializing",
        "models_loaded": list(registry.models.keys()),
        "selected_deployment_model": registry.metadata.get("selected_deployment_model"),
        "environment": settings.sense_env,
    }


@app.get("/api/dataset/summary")
def get_dataset_summary() -> dict[str, Any]:
    overview = analytics.get_eda_overview()
    return {
        "attribution": overview["attribution"],
        "quality_reports": overview["quality_reports"],
        "representative_day": overview["representative_day"],
    }


@app.get("/api/analytics/overview")
def get_analytics_overview() -> dict[str, Any]:
    return analytics.get_eda_overview()


@app.get("/api/analytics/timeseries")
def get_analytics_timeseries(
    split: str = Query(default="train", pattern="^(train|test1|test2)$"),
) -> dict[str, Any]:
    return {"split": split, "series": analytics.get_timeseries(split)}


@app.get("/api/analytics/correlation")
def get_analytics_correlation() -> dict[str, Any]:
    return analytics.get_correlations()


@app.get("/api/models")
def list_models() -> dict[str, Any]:
    return {
        "selected_deployment_model": registry.metadata.get("selected_deployment_model"),
        "available_models": list(registry.models.keys()),
        "feature_columns": registry.metadata.get("feature_columns", []),
        "hyperparameters": registry.metadata.get("hyperparameters", {}),
        "training_bounds": registry.training_bounds,
    }


@app.get("/api/models/metrics")
def get_models_metrics() -> dict[str, Any]:
    ev = analytics.get_evaluation_results()
    return {
        "selected_deployment_model": ev["selected_deployment_model"],
        "test1": ev["test1"],
        "test2": ev["test2"],
        "generalisation_deltas_pp": ev["generalisation_deltas_pp"],
        "dt_scaling_invariance": ev["metadata"].get("dt_scaling_invariance"),
    }


@app.get("/api/models/comparison")
def get_models_comparison() -> dict[str, Any]:
    ev = analytics.get_evaluation_results()
    return {
        "selected_deployment_model": ev["selected_deployment_model"],
        "test1": ev["test1"],
        "test2": ev["test2"],
        "scaling_experiment": ev["scaling_experiment"],
        "sensor_ablation": ev["sensor_ablation"],
        "threshold_analysis": ev["threshold_analysis"],
        "generalisation_deltas_pp": ev["generalisation_deltas_pp"],
    }


@app.get("/api/models/feature-importance")
def get_feature_importance() -> dict[str, Any]:
    ev = analytics.get_evaluation_results()
    return ev["feature_importance"]


@app.post("/api/predict", response_model=PredictionResponse)
def predict_occupancy(payload: SensorReadingInput) -> PredictionResponse:
    try:
        return registry.predict(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict/batch")
def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    for item in payload.readings:
        item_with_model = item.model_copy(update={"model_name": payload.model_name})
        try:
            res = registry.predict(item_with_model)
            results.append(res.model_dump())
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=f"Batch item error: {exc}") from exc
    return {"count": len(results), "model_name": payload.model_name, "predictions": results}


@app.post("/api/agents/compare", response_model=AgentComparisonResponse)
def compare_agents(payload: SensorReadingInput) -> AgentComparisonResponse:
    try:
        return registry.compare_agents(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/controller/simulate", response_model=ControllerDecisionResponse)
def simulate_controller(payload: ControllerStateInput) -> ControllerDecisionResponse:
    return evaluate_controller_state(payload)


@app.post("/api/energy/calculate")
def calculate_energy(payload: EnergyAssumptionsInput) -> dict[str, Any]:
    default_key = registry.metadata.get("selected_deployment_model", "logistic_regression")
    pipe = registry.get_pipeline(default_key)
    return calculate_energy_savings(payload, pipe)


@app.get("/api/simulation/samples")
def get_simulation_samples() -> dict[str, Any]:
    return {"samples": analytics.get_simulation_samples()}


@app.post("/api/feedback")
def submit_verified_feedback(payload: VerifiedFeedbackInput) -> dict[str, Any]:
    try:
        return registry.record_feedback(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/feedback")
def list_verified_feedback() -> dict[str, Any]:
    if registry.learning_agent is None:
        return {"count": 0, "records": []}
    records = registry.learning_agent.load_verified_feedback()
    return {"count": len(records), "records": records[-25:]}

