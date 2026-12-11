"""Integration tests for all FastAPI REST endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient

from backend.app.main import app


def test_api_endpoints_end_to_end() -> None:
    with TestClient(app) as client:
        # Health
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "healthy"
        assert len(r.json()["models_loaded"]) == 4

        # Dataset & Analytics
        assert client.get("/api/dataset/summary").status_code == 200
        assert client.get("/api/analytics/overview").status_code == 200
        assert client.get("/api/analytics/correlation").status_code == 200
        ts = client.get("/api/analytics/timeseries?split=train")
        assert ts.status_code == 200
        assert len(ts.json()["series"]) > 100

        # Models & Metrics
        assert client.get("/api/models").status_code == 200
        assert client.get("/api/models/metrics").status_code == 200
        assert client.get("/api/models/comparison").status_code == 200
        assert client.get("/api/models/feature-importance").status_code == 200

        # Samples & Live Prediction (Occupied & Unoccupied)
        samples = client.get("/api/simulation/samples").json()["samples"]
        assert len(samples) > 0

        occ_payload = {
            "Temperature": 21.75,
            "Humidity": 26.5,
            "Light": 454.0,
            "CO2": 1000.0,
            "model_name": "logistic_regression",
        }
        p_occ = client.post("/api/predict", json=occ_payload)
        assert p_occ.status_code == 200
        assert p_occ.json()["prediction"] == 1
        assert p_occ.json()["humidity_ratio_derived"] is True

        empty_payload = {
            "Temperature": 20.1,
            "Humidity": 26.0,
            "Light": 0.0,
            "CO2": 440.0,
            "HumidityRatio": 0.0038,
            "model_name": "logistic_regression",
        }
        p_empty = client.post("/api/predict", json=empty_payload)
        assert p_empty.status_code == 200
        assert p_empty.json()["prediction"] == 0

        # Batch predict
        b = client.post(
            "/api/predict/batch",
            json={"readings": [occ_payload, empty_payload], "model_name": "knn_scaled"},
        )
        assert b.status_code == 200
        assert b.json()["count"] == 2

        # Invalid sensor reading -> 422
        bad = client.post(
            "/api/predict",
            json={"Temperature": 200.0, "Humidity": 30.0, "Light": 100.0, "CO2": 500.0},
        )
        assert bad.status_code == 422

        # Agent comparison
        comp = client.post("/api/agents/compare", json=occ_payload)
        assert comp.status_code == 200
        assert "reflex_agent" in comp.json()
        assert "learning_agent" in comp.json()

        # Controller simulation
        ctrl = client.post(
            "/api/controller/simulate",
            json={"predicted_occupancy": 0, "continuous_vacant_seconds": 300},
        )
        assert ctrl.status_code == 200
        assert ctrl.json()["lights_on"] is False

        # Energy calculation
        eng = client.post("/api/energy/calculate", json={})
        assert eng.status_code == 200
        assert eng.json()["mode1_assumption_based"]["energy_saved_kwh"]["daily"] == 96.0
