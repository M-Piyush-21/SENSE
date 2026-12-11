"""Energy savings estimation service: Mode 1 (Assumption-based) & Mode 2 (Dataset replay)."""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.pipeline import Pipeline

from backend.app.schemas import EnergyAssumptionsInput
from ml.config import FEATURE_COLUMNS, TARGET_COLUMN, TEST1_FILE, TEST2_FILE, TIMESTAMP_COLUMN, TRAIN_FILE
from ml.preprocessing import load_occupancy_dataset

MAX_CONTIGUOUS_GAP_SECONDS = 300  # 5 minutes; larger gaps are not assumed continuous


def calculate_energy_savings(
    params: EnergyAssumptionsInput,
    deployment_pipeline: Pipeline,
) -> dict[str, Any]:
    """Compute Mode 1 (theoretical assumption-based) and Mode 2 (dataset-replay simulated) savings."""
    # --- Power & Load calculations ---
    lighting_watts_per_room = params.lights_per_room * params.watts_per_light
    ac_watts_per_room = params.acs_per_room * params.watts_per_ac * params.ac_duty_cycle
    total_watts_per_room = lighting_watts_per_room + ac_watts_per_room
    total_kw_per_room = total_watts_per_room / 1000.0

    # --- Mode 1: Theoretical Assumption-Based Estimation ---
    # Formula: Energy saved (kWh) = Power (kW) * Avoided operating hours * Number of rooms
    daily_kwh = total_kw_per_room * params.avoidable_hours_per_day * params.classrooms
    monthly_kwh = daily_kwh * params.operating_days_per_month
    annual_kwh = monthly_kwh * 12.0

    daily_cost = daily_kwh * params.tariff_inr_per_kwh
    monthly_cost = monthly_kwh * params.tariff_inr_per_kwh
    annual_cost = annual_kwh * params.tariff_inr_per_kwh

    # Always-on baseline assuming 8 operating hours/day
    baseline_daily_kwh = total_kw_per_room * 8.0 * params.classrooms
    baseline_daily_cost = baseline_daily_kwh * params.tariff_inr_per_kwh

    mode1 = {
        "label": "Theoretical Assumption-Based Estimate",
        "power_breakdown": {
            "lighting_kw_per_room": round(lighting_watts_per_room / 1000.0, 3),
            "ac_kw_per_room_effective": round(ac_watts_per_room / 1000.0, 3),
            "total_kw_per_room": round(total_kw_per_room, 3),
            "total_kw_all_rooms": round(total_kw_per_room * params.classrooms, 3),
        },
        "energy_saved_kwh": {
            "daily": round(daily_kwh, 2),
            "monthly": round(monthly_kwh, 2),
            "annual": round(annual_kwh, 2),
        },
        "cost_saved_inr": {
            "daily": round(daily_cost, 2),
            "monthly": round(monthly_cost, 2),
            "annual": round(annual_cost, 2),
        },
        "baseline_vs_sense_daily": {
            "always_on_8h_kwh": round(baseline_daily_kwh, 2),
            "with_sense_kwh": round(max(0.0, baseline_daily_kwh - daily_kwh), 2),
            "always_on_8h_inr": round(baseline_daily_cost, 2),
            "with_sense_inr": round(max(0.0, baseline_daily_cost - daily_cost), 2),
        },
    }

    # --- Mode 2: Dataset-Based Replay Simulation ---
    split_map = {"train": TRAIN_FILE, "test1": TEST1_FILE, "test2": TEST2_FILE}
    df = load_occupancy_dataset(split_map[params.dataset_split])
    preds = deployment_pipeline.predict(df[FEATURE_COLUMNS])
    actuals = df[TARGET_COLUMN].to_numpy()
    timestamps = df[TIMESTAMP_COLUMN].astype("int64").to_numpy() // 10**9  # epoch seconds

    total_monitored_sec = 0.0
    actual_vacant_sec = 0.0
    predicted_vacant_sec = 0.0
    correctly_avoided_sec = 0.0
    missed_savings_sec = 0.0
    incorrect_shutdown_sec = 0.0
    skipped_gap_count = 0

    continuous_vacant_sec = 0.0
    controller_off = False

    for i in range(1, len(df)):
        dt_sec = float(timestamps[i] - timestamps[i - 1])
        if dt_sec <= 0 or dt_sec > MAX_CONTIGUOUS_GAP_SECONDS:
            # Handle timestamp gaps properly: do not assume continuous occupancy or vacancy
            skipped_gap_count += 1
            continuous_vacant_sec = 0.0
            controller_off = False
            continue

        total_monitored_sec += dt_sec
        act_prev = int(actuals[i - 1])
        pred_prev = int(preds[i - 1])

        if act_prev == 0:
            actual_vacant_sec += dt_sec
        if pred_prev == 0:
            predicted_vacant_sec += dt_sec
            continuous_vacant_sec += dt_sec
        else:
            continuous_vacant_sec = 0.0
            controller_off = False

        if pred_prev == 0 and continuous_vacant_sec >= params.vacancy_delay_seconds:
            controller_off = True

        if controller_off:
            if act_prev == 0:
                correctly_avoided_sec += dt_sec
            else:
                incorrect_shutdown_sec += dt_sec
        else:
            if act_prev == 0:
                missed_savings_sec += dt_sec

    avoided_hours_single_room = correctly_avoided_sec / 3600.0
    sim_kwh_single_room = total_kw_per_room * avoided_hours_single_room
    sim_kwh_scaled_rooms = sim_kwh_single_room * params.classrooms
    sim_cost_scaled_rooms = sim_kwh_scaled_rooms * params.tariff_inr_per_kwh

    mode2 = {
        "label": f"Dataset-Based Replay Simulation ({params.dataset_split})",
        "dataset_split": params.dataset_split,
        "observations": int(len(df)),
        "skipped_timestamp_gaps": skipped_gap_count,
        "durations_hours": {
            "total_monitored": round(total_monitored_sec / 3600.0, 2),
            "actual_vacant": round(actual_vacant_sec / 3600.0, 2),
            "predicted_vacant": round(predicted_vacant_sec / 3600.0, 2),
            "correctly_avoided_runtime": round(correctly_avoided_sec / 3600.0, 2),
            "missed_saving_opportunities": round(missed_savings_sec / 3600.0, 2),
            "incorrect_shutdown_duration": round(incorrect_shutdown_sec / 3600.0, 2),
        },
        "simulated_savings": {
            "single_room_kwh": round(sim_kwh_single_room, 2),
            "scaled_rooms_kwh": round(sim_kwh_scaled_rooms, 2),
            "scaled_rooms_cost_inr": round(sim_cost_scaled_rooms, 2),
        },
    }

    return {
        "assumptions": params.model_dump(),
        "mode1_assumption_based": mode1,
        "mode2_dataset_replay": mode2,
        "disclaimer": (
            "All energy and cost figures are theoretical estimates or software-simulated replays "
            "of the UCI dataset, not measured institutional electricity bill reductions."
        ),
    }
