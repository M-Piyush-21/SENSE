"""Intelligent classroom appliance controller state machine (software simulation)."""

from __future__ import annotations

from backend.app.schemas import (
    ApplianceRecommendation,
    ControllerDecisionResponse,
    ControllerStateInput,
)

SAFETY_DISCLAIMER = (
    "Software simulation only: no physical classroom appliances are connected. "
    "Emergency lighting, required ventilation, and safety-critical equipment are never controlled."
)


def recommend_appliances_for_prediction(
    prediction: int,
    probability: float | None,
    has_validation_warnings: bool,
    sensor_valid: bool = True,
) -> ApplianceRecommendation:
    """Translate an occupancy prediction into a conservative appliance control recommendation."""
    if not sensor_valid:
        return ApplianceRecommendation(
            lighting="MAINTAIN / DO NOT AUTO-SHUTOFF",
            hvac="MAINTAIN / DO NOT AUTO-SHUTOFF",
            controller_mode="Failsafe (Sensor Fault)",
            reason="Invalid sensor readings detected; automatic shutdown is disabled.",
            safety_note=SAFETY_DISCLAIMER,
        )

    uncertain = probability is not None and (0.35 <= probability <= 0.65)
    if uncertain:
        return ApplianceRecommendation(
            lighting="MAINTAIN ON (Conservative)",
            hvac="MAINTAIN ON (Conservative)",
            controller_mode="Conservative Hold",
            reason=(
                f"Uncertain occupancy probability ({probability:.2%}); "
                "maintaining conservative state to avoid disturbing occupants."
            ),
            safety_note=SAFETY_DISCLAIMER,
        )

    if prediction == 1:
        msg = "Room predicted occupied; lighting and HVAC permitted to remain ON."
        if has_validation_warnings:
            msg += " (Note: out-of-distribution sensor reading warning active.)"
        return ApplianceRecommendation(
            lighting="PERMITTED ON",
            hvac="PERMITTED ON",
            controller_mode="Occupied — Active Comfort",
            reason=msg,
            safety_note=SAFETY_DISCLAIMER,
        )

    return ApplianceRecommendation(
        lighting="ELIGIBLE FOR OFF (after vacancy delay)",
        hvac="ELIGIBLE FOR OFF (after vacancy delay)",
        controller_mode="Vacant — Energy Saving Pending Delay",
        reason="Room predicted unoccupied; eligible for automatic shutoff after continuous vacancy delay.",
        safety_note=SAFETY_DISCLAIMER,
    )


def evaluate_controller_state(state: ControllerStateInput) -> ControllerDecisionResponse:
    """Deterministic state machine for classroom lights & HVAC with vacancy delay & AC restart lock."""
    # 1. Manual override takes highest precedence
    if state.mode == "manual":
        return ControllerDecisionResponse(
            lights_on=state.manual_lights_on,
            hvac_on=state.manual_hvac_on,
            controller_state="MANUAL_OVERRIDE",
            mode="manual",
            manual_override_active=True,
            automatic_shutdown_disabled=True,
            vacancy_delay_remaining_seconds=0,
            ac_restart_locked=False,
            reason="Manual override active; operator controls lighting and HVAC directly.",
            safety_disclaimer=SAFETY_DISCLAIMER,
        )

    # 2. Sensor error failsafe disables automatic shutdown
    if not state.sensor_valid:
        return ControllerDecisionResponse(
            lights_on=True,
            hvac_on=True,
            controller_state="SENSOR_FAILSAFE_HOLD",
            mode="auto",
            manual_override_active=False,
            automatic_shutdown_disabled=True,
            vacancy_delay_remaining_seconds=state.vacancy_delay_seconds,
            ac_restart_locked=False,
            reason="Invalid or missing sensor readings; automatic shutdown disabled for occupant safety.",
            safety_disclaimer=SAFETY_DISCLAIMER,
        )

    # 3. Uncertain prediction maintains conservative state
    is_uncertain = state.probability is not None and (0.35 <= state.probability <= 0.65)
    if is_uncertain:
        return ControllerDecisionResponse(
            lights_on=state.previous_lights_on or True,
            hvac_on=state.previous_hvac_on or True,
            controller_state="UNCERTAIN_CONSERVATIVE_HOLD",
            mode="auto",
            manual_override_active=False,
            automatic_shutdown_disabled=True,
            vacancy_delay_remaining_seconds=state.vacancy_delay_seconds,
            ac_restart_locked=False,
            reason=(
                f"Prediction probability ({state.probability:.2f}) is in uncertainty band [0.35, 0.65]; "
                "maintaining conservative ON state."
            ),
            safety_disclaimer=SAFETY_DISCLAIMER,
        )

    # 4. Occupied room -> permit appliances ON (respecting AC minimum restart interval)
    if state.predicted_occupancy == 1:
        ac_locked = (not state.previous_hvac_on) and (
            state.seconds_since_ac_off < state.ac_min_restart_seconds
        )
        hvac_on = False if ac_locked else True
        reason = "Room predicted occupied; lighting ON."
        if ac_locked:
            remaining_lock = state.ac_min_restart_seconds - state.seconds_since_ac_off
            reason += f" HVAC restart delayed by {remaining_lock}s to protect compressor from short-cycling."
        else:
            reason += " HVAC permitted ON."

        return ControllerDecisionResponse(
            lights_on=True,
            hvac_on=hvac_on,
            controller_state="OCCUPIED_ACTIVE" if not ac_locked else "OCCUPIED_AC_RESTART_LOCK",
            mode="auto",
            manual_override_active=False,
            automatic_shutdown_disabled=False,
            vacancy_delay_remaining_seconds=state.vacancy_delay_seconds,
            ac_restart_locked=ac_locked,
            reason=reason,
            safety_disclaimer=SAFETY_DISCLAIMER,
        )

    # 5. Unoccupied room -> check continuous vacancy delay before shutting OFF
    remaining_delay = max(0, state.vacancy_delay_seconds - state.continuous_vacant_seconds)
    if remaining_delay > 0:
        return ControllerDecisionResponse(
            lights_on=state.previous_lights_on,
            hvac_on=state.previous_hvac_on,
            controller_state="VACANCY_DELAY_COUNTDOWN",
            mode="auto",
            manual_override_active=False,
            automatic_shutdown_disabled=False,
            vacancy_delay_remaining_seconds=remaining_delay,
            ac_restart_locked=False,
            reason=(
                f"Room predicted unoccupied for {state.continuous_vacant_seconds}s; "
                f"waiting {remaining_delay}s more before automatic shutoff to prevent rapid switching."
            ),
            safety_disclaimer=SAFETY_DISCLAIMER,
        )

    # Vacancy delay satisfied -> switch OFF non-essential lights & HVAC
    return ControllerDecisionResponse(
        lights_on=False,
        hvac_on=False,
        controller_state="VACANT_ENERGY_SAVING_OFF",
        mode="auto",
        manual_override_active=False,
        automatic_shutdown_disabled=False,
        vacancy_delay_remaining_seconds=0,
        ac_restart_locked=False,
        reason=(
            f"Continuous vacancy delay ({state.vacancy_delay_seconds}s) satisfied; "
            "classroom lighting and HVAC switched OFF."
        ),
        safety_disclaimer=SAFETY_DISCLAIMER,
    )

