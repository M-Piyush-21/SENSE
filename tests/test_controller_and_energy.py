"""Tests for intelligent appliance controller and energy savings calculator."""

from __future__ import annotations

import joblib

from backend.app.schemas import ControllerStateInput, EnergyAssumptionsInput
from backend.app.services.controller_service import evaluate_controller_state
from backend.app.services.energy_service import calculate_energy_savings
from ml.config import MODELS_DIR


def test_controller_vacancy_delay_and_shutoff() -> None:
    # Not yet past 300s delay -> keep previous ON state
    pending = evaluate_controller_state(
        ControllerStateInput(
            mode="auto",
            predicted_occupancy=0,
            probability=0.1,
            sensor_valid=True,
            continuous_vacant_seconds=120,
            vacancy_delay_seconds=300,
            previous_lights_on=True,
            previous_hvac_on=True,
        )
    )
    assert pending.lights_on is True
    assert pending.hvac_on is True
    assert pending.vacancy_delay_remaining_seconds == 180

    # Past 300s delay -> turn OFF
    shutoff = evaluate_controller_state(
        ControllerStateInput(
            mode="auto",
            predicted_occupancy=0,
            probability=0.1,
            sensor_valid=True,
            continuous_vacant_seconds=300,
            vacancy_delay_seconds=300,
            previous_lights_on=True,
            previous_hvac_on=True,
        )
    )
    assert shutoff.lights_on is False
    assert shutoff.hvac_on is False
    assert shutoff.controller_state == "VACANT_ENERGY_SAVING_OFF"


def test_controller_manual_override_and_sensor_failsafe() -> None:
    manual = evaluate_controller_state(
        ControllerStateInput(
            mode="manual",
            manual_lights_on=False,
            manual_hvac_on=True,
            predicted_occupancy=1,
            sensor_valid=True,
        )
    )
    assert manual.manual_override_active is True
    assert manual.lights_on is False
    assert manual.hvac_on is True

    fault = evaluate_controller_state(
        ControllerStateInput(
            mode="auto",
            predicted_occupancy=0,
            sensor_valid=False,
            continuous_vacant_seconds=600,
        )
    )
    assert fault.automatic_shutdown_disabled is True
    assert fault.lights_on is True
    assert fault.hvac_on is True


def test_controller_ac_restart_protection() -> None:
    locked = evaluate_controller_state(
        ControllerStateInput(
            mode="auto",
            predicted_occupancy=1,
            probability=0.95,
            sensor_valid=True,
            previous_hvac_on=False,
            seconds_since_ac_off=90,
            ac_min_restart_seconds=300,
        )
    )
    assert locked.lights_on is True
    assert locked.hvac_on is False
    assert locked.ac_restart_locked is True


def test_energy_savings_calculations() -> None:
    pipe = joblib.load(MODELS_DIR / "logistic_regression.joblib")
    params = EnergyAssumptionsInput()  # Default assumptions from specification
    res = calculate_energy_savings(params, pipe)

    m1 = res["mode1_assumption_based"]
    # 10 lights * 20W = 0.2 kW; 2 ACs * 1500W = 3.0 kW -> 3.2 kW/room
    assert m1["power_breakdown"]["total_kw_per_room"] == 3.2
    # 3.2 kW * 3h * 10 rooms = 96.0 kWh/day
    assert m1["energy_saved_kwh"]["daily"] == 96.0
    assert m1["cost_saved_inr"]["daily"] == 960.0

    m2 = res["mode2_dataset_replay"]
    assert m2["durations_hours"]["correctly_avoided_runtime"] > 0
    assert m2["simulated_savings"]["scaled_rooms_kwh"] > 0

