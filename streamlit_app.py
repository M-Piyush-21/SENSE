"""SENSE — Privacy-First Occupancy Intelligence (Standalone Streamlit Deployment)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path for Streamlit Cloud & local execution
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas import (
    ControllerStateInput,
    EnergyAssumptionsInput,
    SensorReadingInput,
    VerifiedFeedbackInput,
)
from backend.app.services.analytics_service import AnalyticsService
from backend.app.services.controller_service import evaluate_controller_state
from backend.app.services.energy_service import calculate_energy_savings
from backend.app.services.model_service import ModelRegistry
from ml.config import ARTIFACTS_DIR, CHARTS_DIR, DATASET_ATTRIBUTION
from ml.eda import run_eda
from ml.train_and_evaluate import run_training_and_evaluation

st.set_page_config(
    page_title="SENSE — Privacy-First Occupancy Intelligence",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading trained ML models and analytics...")
def load_sense_runtime() -> tuple[ModelRegistry, AnalyticsService]:
    """Load saved models and analytics artifacts, generating them if absent."""
    meta_file = ARTIFACTS_DIR / "metrics" / "model_metadata.json"
    eda_file = ARTIFACTS_DIR / "analytics" / "eda_overview.json"
    if not eda_file.exists():
        run_eda()
    if not meta_file.exists():
        run_training_and_evaluation()

    registry = ModelRegistry(ARTIFACTS_DIR)
    registry.load()
    analytics = AnalyticsService(ARTIFACTS_DIR)
    return registry, analytics


registry, analytics = load_sense_runtime()

PAGES = [
    "Overview",
    "Live Prediction",
    "Sensor Analytics",
    "Model Intelligence",
    "Agent Lab",
    "Energy Intelligence",
    "Privacy & Ethics",
    "Project Information",
]

with st.sidebar:
    st.markdown("## SENSE")
    st.caption("Privacy-First Occupancy Intelligence")
    st.caption("*Understand spaces. Not identities.*")
    st.divider()
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.divider()
    st.caption("100% Camera-Free · UCI Occupancy Proxy")
    st.caption(f"Deployment Model: `{registry.metadata.get('selected_deployment_model', 'logistic_regression')}`")


def render_overview() -> None:
    st.title("Classroom Occupancy Overview")
    st.caption(
        "Privacy-first environmental intelligence for classroom lighting and HVAC optimization. "
        "Simulated readings replayed from the UCI dataset (not live IoT hardware)."
    )

    samples = analytics.get_simulation_samples()
    if "overview_idx" not in st.session_state:
        st.session_state.overview_idx = 0

    col_btn, _ = st.columns([1, 3])
    if col_btn.button("Simulate Next Classroom Reading"):
        st.session_state.overview_idx = (st.session_state.overview_idx + 1) % len(samples)

    sample = samples[st.session_state.overview_idx]
    pred = registry.predict(
        SensorReadingInput(
            Temperature=sample["Temperature"],
            Humidity=sample["Humidity"],
            Light=sample["Light"],
            CO2=sample["CO2"],
            HumidityRatio=sample["HumidityRatio"],
            model_name="logistic_regression",
        )
    )
    eval_res = analytics.get_evaluation_results()
    lr_t1 = eval_res["test1"]["logistic_regression"]
    lr_t2 = eval_res["test2"]["logistic_regression"]
    energy = calculate_energy_savings(
        EnergyAssumptionsInput(),
        registry.get_pipeline("logistic_regression"),
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Simulated Occupancy",
        pred.occupancy_status,
        f"P={pred.probability:.1%} · Actual: {'Occupied' if sample['actual_occupancy'] == 1 else 'Empty'}",
    )
    c2.metric(
        "Lighting & HVAC",
        "Active (ON)" if pred.prediction == 1 else "Eligible OFF",
        pred.appliance_recommendation.controller_mode,
    )
    c3.metric(
        "Selected ML Model",
        "Logistic Regression",
        f"T1 F1: {lr_t1['f1_score']:.1%} · T2 F1: {lr_t2['f1_score']:.1%}",
    )
    c4.metric(
        "Est. Monthly Savings",
        f"{energy['mode1_assumption_based']['energy_saved_kwh']['monthly']:,.0f} kWh",
        f"₹{energy['mode1_assumption_based']['cost_saved_inr']['monthly']:,.0f} / mo (theoretical)",
    )

    st.subheader("Simulated Classroom Sensor Telemetry")
    st.caption(f"Source: `{sample['source']}` ({sample['date']})")
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Temperature", f"{sample['Temperature']:.2f} °C")
    s2.metric("Relative Humidity", f"{sample['Humidity']:.2f} %")
    s3.metric("Light Intensity", f"{sample['Light']:.1f} lux")
    s4.metric("CO2 Concentration", f"{sample['CO2']:.1f} ppm")

    ts = pd.DataFrame(analytics.get_timeseries("test1")[:120])
    ts["date"] = pd.to_datetime(ts["date"])
    st.subheader("Environmental Sensor Trend (Test 1 Replay)")
    st.line_chart(ts.set_index("date")[["CO2", "Light"]])


def render_live_prediction() -> None:
    st.title("Live Occupancy Prediction")
    st.caption(
        "Enter environmental sensor readings or select an actual UCI dataset observation to run live ML inference."
    )

    samples = analytics.get_simulation_samples()
    sample_labels = ["-- Manual Input --"] + [
        f"{s['date'][:16].replace('T', ' ')} | Actual: {'Occupied' if s['actual_occupancy'] == 1 else 'Empty'} "
        f"(Light={s['Light']} lx, CO2={s['CO2']} ppm)"
        for s in samples
    ]

    col_left, col_right = st.columns([5, 7], gap="large")
    with col_left:
        p1, p2 = st.columns(2)
        if p1.button("Occupied Preset", use_container_width=True):
            occ = next(s for s in samples if s["actual_occupancy"] == 1)
            st.session_state.lp_temp = occ["Temperature"]
            st.session_state.lp_hum = occ["Humidity"]
            st.session_state.lp_light = occ["Light"]
            st.session_state.lp_co2 = occ["CO2"]
            st.session_state.lp_actual = occ["actual_occupancy"]
        if p2.button("Unoccupied Preset", use_container_width=True):
            emp = next(s for s in samples if s["actual_occupancy"] == 0)
            st.session_state.lp_temp = emp["Temperature"]
            st.session_state.lp_hum = emp["Humidity"]
            st.session_state.lp_light = emp["Light"]
            st.session_state.lp_co2 = emp["CO2"]
            st.session_state.lp_actual = emp["actual_occupancy"]

        chosen = st.selectbox("Dataset Sample Selector", sample_labels)
        if chosen != "-- Manual Input --":
            idx = sample_labels.index(chosen) - 1
            s = samples[idx]
            st.session_state.lp_temp = s["Temperature"]
            st.session_state.lp_hum = s["Humidity"]
            st.session_state.lp_light = s["Light"]
            st.session_state.lp_co2 = s["CO2"]
            st.session_state.lp_actual = s["actual_occupancy"]

        temp = st.number_input("Temperature (°C)", value=float(st.session_state.get("lp_temp", 21.75)), step=0.1)
        hum = st.number_input("Relative Humidity (%)", value=float(st.session_state.get("lp_hum", 26.50)), step=0.5)
        light = st.number_input("Light Intensity (lux)", value=float(st.session_state.get("lp_light", 454.0)), step=10.0)
        co2 = st.number_input("CO2 Concentration (ppm)", value=float(st.session_state.get("lp_co2", 944.0)), step=10.0)
        hr_text = st.text_input(
            "HumidityRatio (optional — auto-computed via ASHRAE psychrometrics if blank)",
            value="",
        )
        model_name = st.selectbox(
            "Classifier Pipeline",
            ["logistic_regression", "knn_scaled", "knn_unscaled", "decision_tree"],
            format_func=lambda k: {
                "logistic_regression": "Logistic Regression (Selected Deployment Model)",
                "knn_scaled": "KNN (StandardScaler)",
                "knn_unscaled": "KNN (Unscaled Baseline)",
                "decision_tree": "Decision Tree",
            }[k],
        )

    with col_right:
        try:
            hr_val = float(hr_text) if hr_text.strip() else None
            res = registry.predict(
                SensorReadingInput(
                    Temperature=temp,
                    Humidity=hum,
                    Light=light,
                    CO2=co2,
                    HumidityRatio=hr_val,
                    model_name=model_name,  # type: ignore[arg-type]
                )
            )
            if "lp_actual" in st.session_state:
                st.info(
                    f"Dataset Ground Truth for Selected Sample: "
                    f"**{'Occupied (1)' if st.session_state.lp_actual == 1 else 'Unoccupied (0)'}**"
                )
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted State", res.occupancy_status)
            m2.metric(
                "Estimated Probability",
                f"{res.probability:.2%}" if res.probability is not None else "N/A (Deterministic)",
            )
            m3.metric(
                "HumidityRatio Used",
                f"{res.humidity_ratio_used:.6f}",
                "Derived" if res.humidity_ratio_derived else "Provided",
            )

            if res.warnings:
                for w in res.warnings:
                    st.warning(w)

            st.subheader("Simulated Appliance Recommendation")
            st.write(f"**Mode:** {res.appliance_recommendation.controller_mode}")
            st.write(f"- **Lighting:** {res.appliance_recommendation.lighting}")
            st.write(f"- **HVAC:** {res.appliance_recommendation.hvac}")
            st.caption(res.appliance_recommendation.reason)
            st.caption(res.appliance_recommendation.safety_note)
            st.success(res.explanation)
        except ValueError as exc:
            st.error(f"Input Validation Error: {exc}")


def render_sensor_analytics() -> None:
    st.title("Sensor Analytics & Exploratory Data Analysis (FDS-CO3)")
    overview = analytics.get_eda_overview()
    corr = analytics.get_correlations()

    c1, c2, c3 = st.columns(3)
    split = c1.selectbox("Dataset Split", ["train", "test1", "test2"], format_func=str.upper)
    sensor = c2.selectbox("Sensor", ["Light", "CO2", "Temperature", "Humidity", "HumidityRatio"])
    window = c3.slider("Time-Series Points", min_value=60, max_value=1000, value=300, step=30)

    q = overview["quality_reports"][split]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Observations", f"{q['rows']:,}")
    k2.metric("Occupied Rate", f"{q['occupancy_rate_pct']}%")
    k3.metric("Missing / Invalid", "0 / 0")
    k4.metric("Repeated Sensor Rows", f"{q['duplicate_sensor_rows']:,}", "Retained as valid time-series")

    ts = pd.DataFrame(analytics.get_timeseries(split)[:window])
    ts["date"] = pd.to_datetime(ts["date"])
    st.subheader(f"{sensor} Time-Series ({split.upper()})")
    st.line_chart(ts.set_index("date")[[sensor]])
    st.caption("Ground-Truth Occupancy (0 = Empty, 1 = Occupied)")
    st.area_chart(ts.set_index("date")[["Occupancy"]], height=130)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader(f"Hourly Occupancy Rate ({split.upper()})")
        hourly_df = pd.DataFrame(overview["hourly_profiles"][split]).set_index("hour")
        st.bar_chart(hourly_df[["occupancy_rate_pct"]])
    with col_b:
        st.subheader(f"Pearson Correlation Matrix ({split.upper()})")
        corr_s = corr[split]
        corr_df = pd.DataFrame(corr_s["matrix"], index=corr_s["columns"], columns=corr_s["columns"])
        st.dataframe(corr_df.round(3), use_container_width=True)

    st.subheader("Computed EDA Findings")
    for f in overview["findings"]:
        st.markdown(f"- {f}")

    rep_chart = CHARTS_DIR / "eda_representative_day_timeseries.png"
    if rep_chart.exists():
        st.subheader(f"Representative Day Profile ({overview['representative_day']})")
        st.image(str(rep_chart), use_container_width=True)


def render_model_intelligence() -> None:
    st.title("Model Intelligence & Generalisation (MLB-CO1, MLB-CO2, MLB-CO5)")
    ev = analytics.get_evaluation_results()
    split = st.radio(
        "Evaluation Split",
        ["test1", "test2"],
        horizontal=True,
        format_func=lambda s: "Test 1 (Validation · 2,665 rows)" if s == "test1" else "Test 2 (Frozen Held-Out · 9,752 rows)",
    )

    rows = []
    for k, m in ev[split].items():
        cm = m["confusion_matrix"]
        rows.append({
            "Model": m["display_name"],
            "Accuracy": f"{m['accuracy']*100:.2f}%",
            "Precision": f"{m['precision']*100:.2f}%",
            "Recall (Occ.)": f"{m['recall']*100:.2f}%",
            "F1 Score": f"{m['f1_score']*100:.2f}%",
            "ROC-AUC": m["roc_auc"] if m["roc_auc"] is not None else "—",
            "CM (TN/FP/FN/TP)": f"{cm['tn']}/{cm['fp']}/{cm['fn']}/{cm['tp']}",
            "Test 2 Δ F1 (pp)": ev["generalisation_deltas_pp"][k]["f1_diff_pp"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    col_fi, col_sc = st.columns(2)
    with col_fi:
        st.subheader("Logistic Regression Coefficients & DT Importance")
        fi = ev["feature_importance"]
        fi_df = pd.DataFrame([
            {
                "Feature": c["feature"],
                "LR Coef (z)": c["coefficient"],
                "LR Odds Ratio": c["odds_ratio"],
                "DT Importance": fi["decision_tree_importance"][i]["importance"],
            }
            for i, c in enumerate(fi["logistic_regression_coefficients"])
        ])
        st.dataframe(fi_df, use_container_width=True, hide_index=True)

    with col_sc:
        st.subheader("Feature Scaling Experiment (MLB-CO1)")
        sc = ev["scaling_experiment"]
        dist = sc["distance_example"]
        st.write(
            f"KNN (`k={sc['k']}`) Test 1 F1: **Unscaled {sc['test1_unscaled']['f1_score']:.2%}** vs "
            f"**Scaled {sc['test1_scaled']['f1_score']:.2%}**."
        )
        st.write(
            f"Before scaling, `CO2` + `Light` account for "
            f"**{dist['unscaled_sq_contribution_pct']['CO2'] + dist['unscaled_sq_contribution_pct']['Light']:.2f}%** "
            f"of Euclidean distance, while `HumidityRatio` accounts for "
            f"**{dist['unscaled_sq_contribution_pct']['HumidityRatio']:.2e}%**."
        )
        st.caption(
            "Because Light and CO2 carry the strongest occupancy signal, unscaled variance suppresses "
            "cross-day Temperature/Humidity drift on Test 1 & Test 2."
        )

    c_ab, c_th = st.columns(2)
    with c_ab:
        st.subheader("Sensor Ablation (Test 1)")
        st.dataframe(pd.DataFrame(ev["sensor_ablation"]), use_container_width=True, hide_index=True)
    with c_th:
        st.subheader("Threshold Analysis (Chronological Val)")
        th_df = pd.DataFrame(ev["threshold_analysis"]).set_index("threshold")
        st.line_chart(th_df[["recall", "precision", "f1_score"]])

    for cname, title in [
        ("knn_scaling_comparison.png", "KNN Scaling Comparison"),
        ("eval_confusion_matrices.png", "Confusion Matrices (Test 1 & Held-Out Test 2)"),
        ("eval_roc_curves.png", "ROC Curves (Test 1 & Held-Out Test 2)"),
    ]:
        p = CHARTS_DIR / cname
        if p.exists():
            st.subheader(title)
            st.image(str(p), use_container_width=True)


def render_agent_lab() -> None:
    st.title("AI Agent Lab (FDS-CO1)")
    st.caption(
        "Side-by-side comparison of Simple Reflex Agent vs Learning Agent on identical sensor inputs, "
        "plus vacancy-delay simulation and privacy-safe verified feedback."
    )

    p1, p2, _ = st.columns([1, 1, 2])
    if p1.button("Daylight Empty Room Trap"):
        st.session_state.ag_t, st.session_state.ag_h = 21.8, 27.0
        st.session_state.ag_l, st.session_state.ag_c = 420.0, 450.0
    if p2.button("Residual CO2 Trap"):
        st.session_state.ag_t, st.session_state.ag_h = 20.4, 28.5
        st.session_state.ag_l, st.session_state.ag_c = 0.0, 820.0

    c1, c2, c3, c4 = st.columns(4)
    t = c1.number_input("Temperature (°C)", value=float(st.session_state.get("ag_t", 21.8)), key="ag_ti")
    h = c2.number_input("Humidity (%)", value=float(st.session_state.get("ag_h", 27.0)), key="ag_hi")
    l = c3.number_input("Light (lux)", value=float(st.session_state.get("ag_l", 420.0)), key="ag_li")
    c = c4.number_input("CO2 (ppm)", value=float(st.session_state.get("ag_c", 450.0)), key="ag_ci")

    comp = registry.compare_agents(SensorReadingInput(Temperature=t, Humidity=h, Light=l, CO2=c))
    ev = analytics.get_evaluation_results()
    rf_t2 = ev["test2"]["simple_reflex_agent"]
    lr_t2 = ev["test2"]["logistic_regression"]

    col_r, col_l = st.columns(2)
    with col_r:
        st.subheader("Simple Reflex Agent")
        st.metric("Decision", comp.reflex_agent["status"])
        st.write(comp.reflex_agent["explanation"])
        st.caption(
            f"Test 2: Acc {rf_t2['accuracy']:.1%} · Prec {rf_t2['precision']:.1%} · Rec {rf_t2['recall']:.1%}"
        )
    with col_l:
        st.subheader("Learning Agent (ML)")
        prob_str = f"{comp.learning_agent['probability']:.1%}" if comp.learning_agent["probability"] is not None else "—"
        st.metric("Decision", comp.learning_agent["status"], f"P(Occupied) = {prob_str}")
        st.write(comp.learning_agent["explanation"])
        st.caption(
            f"Test 2: Acc {lr_t2['accuracy']:.1%} · Prec {lr_t2['precision']:.1%} · Rec {lr_t2['recall']:.1%}"
        )

    st.info(comp.difference_explanation)

    col_ctrl, col_fb = st.columns(2)
    with col_ctrl:
        st.subheader("Vacancy Delay & Controller Simulator")
        mode = st.selectbox("Controller Mode", ["auto", "manual"])
        vacant_sec = st.slider("Continuous Vacant Duration (sec)", 0, 600, 180, 30)
        ctrl = evaluate_controller_state(
            ControllerStateInput(
                mode=mode,  # type: ignore[arg-type]
                predicted_occupancy=comp.learning_agent["prediction"],
                probability=comp.learning_agent["probability"],
                continuous_vacant_seconds=vacant_sec,
            )
        )
        st.write(f"**State:** `{ctrl.controller_state}` | **Lights:** {'ON' if ctrl.lights_on else 'OFF'} | **HVAC:** {'ON' if ctrl.hvac_on else 'OFF'}")
        st.caption(ctrl.reason)

    with col_fb:
        st.subheader("Verified Feedback (No Personal Data)")
        fb_label = st.selectbox("Verified Occupancy Label", [1, 0], format_func=lambda x: "Occupied (1)" if x == 1 else "Unoccupied (0)")
        b1, b2 = st.columns(2)
        if b1.button("Save Verified Feedback"):
            out = registry.record_feedback(
                VerifiedFeedbackInput(Temperature=t, Humidity=h, Light=l, CO2=c, verified_occupancy=fb_label, retrain=False)
            )
            st.success(f"Saved anonymized feedback (total: {out['total_feedback_count']}).")
        if b2.button("Save & Controlled Retrain"):
            out = registry.record_feedback(
                VerifiedFeedbackInput(Temperature=t, Humidity=h, Light=l, CO2=c, verified_occupancy=fb_label, retrain=True)
            )
            st.success(f"Retrained on {out['retrain_result']['total_training_rows']} rows.")


def render_energy_intelligence() -> None:
    st.title("Energy Intelligence & Savings Estimator")
    st.caption("Mode 1 (Theoretical Assumption-Based) & Mode 2 (Dataset-Replay Simulation). Estimates only, not measured utility bills.")

    col_in, col_out = st.columns([5, 7], gap="large")
    with col_in:
        c1, c2 = st.columns(2)
        classrooms = c1.number_input("Classrooms", 1, 500, 10)
        lights = c2.number_input("LED Lights / Room", 0, 100, 10)
        w_light = c1.number_input("Watts / Light", 0.0, 500.0, 20.0)
        acs = c2.number_input("ACs / Room", 0, 20, 2)
        w_ac = c1.number_input("Watts / AC", 0.0, 10000.0, 1500.0)
        empty_hrs = c2.number_input("Empty Hours / Day", 0.0, 24.0, 3.0)
        days = c1.number_input("Operating Days / Mo", 1, 31, 26)
        tariff = c2.number_input("Tariff (₹ / kWh)", 0.0, 100.0, 10.0)
        duty = st.slider("AC Duty Cycle", 0.1, 1.0, 1.0, 0.1)
        split = st.selectbox("Mode 2 Replay Dataset", ["test2", "test1", "train"])

    res = calculate_energy_savings(
        EnergyAssumptionsInput(
            classrooms=int(classrooms),
            lights_per_room=int(lights),
            watts_per_light=float(w_light),
            acs_per_room=int(acs),
            watts_per_ac=float(w_ac),
            avoidable_hours_per_day=float(empty_hrs),
            operating_days_per_month=int(days),
            tariff_inr_per_kwh=float(tariff),
            ac_duty_cycle=float(duty),
            dataset_split=split,  # type: ignore[arg-type]
        ),
        registry.get_pipeline("logistic_regression"),
    )
    m1 = res["mode1_assumption_based"]
    m2 = res["mode2_dataset_replay"]

    with col_out:
        k1, k2, k3 = st.columns(3)
        k1.metric("Daily Savings", f"{m1['energy_saved_kwh']['daily']} kWh", f"₹{m1['cost_saved_inr']['daily']:,.0f}")
        k2.metric("Monthly Savings", f"{m1['energy_saved_kwh']['monthly']:,.0f} kWh", f"₹{m1['cost_saved_inr']['monthly']:,.0f}")
        k3.metric("Annual Savings", f"{m1['energy_saved_kwh']['annual']:,.0f} kWh", f"₹{m1['cost_saved_inr']['annual']:,.0f}")

        st.subheader("Mode 1: Always-On 8h Baseline vs SENSE (Daily kWh)")
        base_df = pd.DataFrame({
            "Scenario": ["Always-On (8h)", "With SENSE"],
            "Daily kWh": [m1["baseline_vs_sense_daily"]["always_on_8h_kwh"], m1["baseline_vs_sense_daily"]["with_sense_kwh"]],
        }).set_index("Scenario")
        st.bar_chart(base_df)

        st.subheader(f"Mode 2: {m2['label']}")
        d1, d2, d3 = st.columns(3)
        d1.metric("Actual Vacant", f"{m2['durations_hours']['actual_vacant']} hrs")
        d2.metric("Correctly Avoided", f"{m2['durations_hours']['correctly_avoided_runtime']} hrs")
        d3.metric("Incorrect Shutoff", f"{m2['durations_hours']['incorrect_shutdown_duration']} hrs")
        st.write(
            f"Simulated savings across {classrooms} rooms: **{m2['simulated_savings']['scaled_rooms_kwh']:,.2f} kWh** "
            f"(**₹{m2['simulated_savings']['scaled_rooms_cost_inr']:,.2f}**)."
        )
        st.caption(res["disclaimer"])


def render_privacy_ethics() -> None:
    st.title("Privacy & Responsible AI Ethics (FDS-CO5)")
    st.markdown((PROJECT_ROOT / "docs" / "PRIVACY_POLICY_DRAFT.md").read_text(encoding="utf-8"))


def render_project_info() -> None:
    st.title("Project Information & Course Outcome Mapping")
    st.markdown(f"**Dataset Citation:** {DATASET_ATTRIBUTION['citation']} ({DATASET_ATTRIBUTION['license']})")
    st.info(DATASET_ATTRIBUTION["environment_note"])
    st.markdown((PROJECT_ROOT / "docs" / "PROJECT_REPORT.md").read_text(encoding="utf-8"))


DISPATCH = {
    "Overview": render_overview,
    "Live Prediction": render_live_prediction,
    "Sensor Analytics": render_sensor_analytics,
    "Model Intelligence": render_model_intelligence,
    "Agent Lab": render_agent_lab,
    "Energy Intelligence": render_energy_intelligence,
    "Privacy & Ethics": render_privacy_ethics,
    "Project Information": render_project_info,
}

DISPATCH[page]()

