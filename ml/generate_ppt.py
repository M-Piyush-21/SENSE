"""Generate a futuristic minimalist 9-slide presentation for SENSE."""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = PROJECT_ROOT / "artifacts" / "charts"
OUT_PPT = PROJECT_ROOT / "docs" / "SENSE_Presentation.pptx"

# Futuristic Minimalist Palette (Obsidian + Sage Emerald)
BG_DARK = RGBColor(14, 18, 17)        # #0E1211
CARD_BG = RGBColor(23, 29, 27)        # #171D1B
CARD_BORDER = RGBColor(42, 54, 49)    # #2A3631
SAGE_GLOW = RGBColor(74, 222, 128)    # #4ADE80
SAGE_MUTED = RGBColor(59, 102, 80)    # #3B6650
TEXT_MAIN = RGBColor(243, 245, 244)   # #F3F5F4
TEXT_SUB = RGBColor(154, 165, 160)    # #9AA5A0
AMBER = RGBColor(245, 158, 11)        # #F59E0B
FONT_NAME = "Inter"


def _set_bg(slide) -> None:
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = BG_DARK


def _add_header(slide, tag: str, title: str, slide_num: int) -> None:
    # Subtle top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.6), Inches(0.42), Inches(0.45), Inches(0.05))
    bar.fill.solid()
    bar.fill.fore_color.rgb = SAGE_GLOW
    bar.line.fill.background()

    # Tag pill text
    tb_tag = slide.shapes.add_textbox(Inches(1.15), Inches(0.32), Inches(9.5), Inches(0.3))
    p = tb_tag.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = tag.upper()
    r.font.name = FONT_NAME
    r.font.size = Pt(10)
    r.font.bold = True
    r.font.color.rgb = SAGE_GLOW

    # Slide number
    tb_num = slide.shapes.add_textbox(Inches(11.8), Inches(0.32), Inches(0.9), Inches(0.3))
    p_n = tb_num.text_frame.paragraphs[0]
    p_n.alignment = PP_ALIGN.RIGHT
    r_n = p_n.add_run()
    r_n.text = f"0{slide_num} / 09"
    r_n.font.name = FONT_NAME
    r_n.font.size = Pt(10)
    r_n.font.color.rgb = TEXT_SUB

    # Main Title
    tb_title = slide.shapes.add_textbox(Inches(0.6), Inches(0.65), Inches(12.1), Inches(0.6))
    p_t = tb_title.text_frame.paragraphs[0]
    r_t = p_t.add_run()
    r_t.text = title
    r_t.font.name = FONT_NAME
    r_t.font.size = Pt(26)
    r_t.font.bold = True
    r_t.font.color.rgb = TEXT_MAIN


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str | None = None,
    accent: RGBColor = SAGE_GLOW,
):
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE,
        Inches(left),
        Inches(top),
        Inches(width),
        Inches(height),
    )
    card.adjustments[0] = 0.04
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = CARD_BORDER
    card.line.width = Pt(1)

    if title:
        tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(0.38))
        p = tb.text_frame.paragraphs[0]
        r = p.add_run()
        r.text = title
        r.font.name = FONT_NAME
        r.font.size = Pt(13)
        r.font.bold = True
        r.font.color.rgb = accent
    return card


def _add_bullets(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    font_size: int = 12,
) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(7)
        if lead:
            r1 = p.add_run()
            r1.text = f"▸ {lead}: "
            r1.font.name = FONT_NAME
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = TEXT_MAIN
        r2 = p.add_run()
        r2.text = body
        r2.font.name = FONT_NAME
        r2.font.size = Pt(font_size)
        r2.font.color.rgb = TEXT_SUB


def _add_kpi(slide, left: float, top: float, width: float, height: float, label: str, value: str, sub: str) -> None:
    _add_card(slide, left, top, width, height)
    tb = slide.shapes.add_textbox(Inches(left + 0.2), Inches(top + 0.18), Inches(width - 0.4), Inches(height - 0.3))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = label.upper()
    r1.font.name = FONT_NAME
    r1.font.size = Pt(10)
    r1.font.color.rgb = TEXT_SUB

    p2 = tf.add_paragraph()
    p2.space_before = Pt(4)
    r2 = p2.add_run()
    r2.text = value
    r2.font.name = FONT_NAME
    r2.font.size = Pt(24)
    r2.font.bold = True
    r2.font.color.rgb = SAGE_GLOW

    p3 = tf.add_paragraph()
    p3.space_before = Pt(4)
    r3 = p3.add_run()
    r3.text = sub
    r3.font.name = FONT_NAME
    r3.font.size = Pt(10)
    r3.font.color.rgb = TEXT_SUB


def build_presentation() -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # --- SLIDE 1: TITLE & VISION ---
    s1 = prs.slides.add_slide(blank)
    _set_bg(s1)

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(1.1), Inches(4.6), Inches(0.4))
    badge.adjustments[0] = 0.5
    badge.fill.solid()
    badge.fill.fore_color.rgb = CARD_BG
    badge.line.color.rgb = SAGE_MUTED
    tf_b = badge.text_frame
    tf_b.vertical_anchor = MSO_ANCHOR.MIDDLE
    p_b = tf_b.paragraphs[0]
    p_b.alignment = PP_ALIGN.CENTER
    r_b = p_b.add_run()
    r_b.text = "B.TECH CSE SEM VII · FDS & MLB CASE STUDY"
    r_b.font.name = FONT_NAME
    r_b.font.size = Pt(10)
    r_b.font.bold = True
    r_b.font.color.rgb = SAGE_GLOW

    tb_h = s1.shapes.add_textbox(Inches(0.8), Inches(1.75), Inches(11.7), Inches(1.6))
    tf_h = tb_h.text_frame
    tf_h.word_wrap = True
    p_h1 = tf_h.paragraphs[0]
    r_h1 = p_h1.add_run()
    r_h1.text = "SENSE"
    r_h1.font.name = FONT_NAME
    r_h1.font.size = Pt(54)
    r_h1.font.bold = True
    r_h1.font.color.rgb = TEXT_MAIN

    p_h2 = tf_h.add_paragraph()
    r_h2 = p_h2.add_run()
    r_h2.text = "Privacy-First Occupancy Intelligence — Understand spaces. Not identities."
    r_h2.font.name = FONT_NAME
    r_h2.font.size = Pt(20)
    r_h2.font.color.rgb = SAGE_GLOW

    tb_sub = s1.shapes.add_textbox(Inches(0.8), Inches(3.55), Inches(11.5), Inches(0.8))
    tf_sub = tb_sub.text_frame
    tf_sub.word_wrap = True
    p_s = tf_sub.paragraphs[0]
    r_s = p_s.add_run()
    r_s.text = (
        "Detecting classroom occupancy using Temperature, Humidity, Light, and CO2 sensors "
        "to automate lighting & HVAC energy savings — with zero cameras, microphones, or personal tracking."
    )
    r_s.font.name = FONT_NAME
    r_s.font.size = Pt(14)
    r_s.font.color.rgb = TEXT_SUB

    _add_kpi(s1, 0.8, 4.7, 2.75, 1.55, "Held-Out Accuracy", "99.28%", "Logistic Regression (Test 2)")
    _add_kpi(s1, 3.8, 4.7, 2.75, 1.55, "Occupied Recall", "99.32%", "Protects occupant comfort")
    _add_kpi(s1, 6.8, 4.7, 2.75, 1.55, "Cameras Used", "0", "100% environmental sensing")
    _add_kpi(s1, 9.8, 4.7, 2.75, 1.55, "Est. Savings", "2,496 kWh", "₹24,960 / month (10 rooms)")

    tb_url = s1.shapes.add_textbox(Inches(0.8), Inches(6.6), Inches(11.7), Inches(0.4))
    p_u = tb_url.text_frame.paragraphs[0]
    r_u = p_u.add_run()
    r_u.text = "Live Deployment: https://m5ik3v4edzz278dcn3zkee.streamlit.app/"
    r_u.font.name = FONT_NAME
    r_u.font.size = Pt(12)
    r_u.font.color.rgb = TEXT_SUB

    # --- SLIDE 2: PROBLEM DEFINITION & AI AGENTS (5 Marks · FDS-CO1) ---
    s2 = prs.slides.add_slide(blank)
    _set_bg(s2)
    _add_header(s2, "Evaluation 1 · Problem Definition & Agents (FDS-CO1)", "The Problem & Intelligent Agent Design", 2)

    _add_card(s2, 0.6, 1.45, 5.9, 2.6, "Why Cameras Fail & Why SENSE Works")
    _add_bullets(s2, 0.82, 1.95, 5.45, 2.0, [
        ("Energy Waste", "Classrooms leave lights & ACs running in empty rooms."),
        ("Privacy Objection", "Faculty reject CCTV cameras & Wi-Fi/MAC tracking."),
        ("Camera-Free Solution", "Infer binary occupancy (0/1) purely from 5 room physics sensors."),
    ])

    _add_card(s2, 6.8, 1.45, 5.9, 2.6, "PEAS Framework & Environment")
    _add_bullets(s2, 7.02, 1.95, 5.45, 2.0, [
        ("Performance", "Accuracy, Occupied Recall, Energy (kWh), Comfort, Privacy."),
        ("Environment", "Partially observable, dynamic, sequential, stochastic, continuous."),
        ("Actuators / Sensors", "Simulated Lights & HVAC + Manual Override | 5 Env. Sensors."),
    ])

    _add_card(s2, 0.6, 4.3, 5.9, 2.7, "Simple Reflex Agent (Rule-Based)", AMBER)
    _add_bullets(s2, 0.82, 4.8, 5.45, 2.0, [
        ("Frozen Rules", "Light > 350 lux OR CO2 > 750 ppm → Occupied; else Empty."),
        ("Limitation", "Sunlight in empty rooms & lingering CO2 cause 1,874 false positives on Test 2 (52.17% precision)."),
    ])

    _add_card(s2, 6.8, 4.3, 5.9, 2.7, "Learning Agent (4-Component Architecture)")
    _add_bullets(s2, 7.02, 4.8, 5.45, 2.0, [
        ("Performance & Critic", "Trained LR Pipeline + evaluates against verified labels."),
        ("Problem Gen & Learner", "Flags uncertain cases (P ∈ [0.35, 0.65]); controlled retrain on anonymized feedback."),
    ])

    # --- SLIDE 3: DATA COLLECTION & PREPROCESSING (5 Marks) ---
    s3 = prs.slides.add_slide(blank)
    _set_bg(s3)
    _add_header(s3, "Evaluation 2 · Data Collection & Preprocessing", "UCI Dataset & Leakage-Free Pipeline", 3)

    _add_card(s3, 0.6, 1.45, 6.0, 3.1, "Dataset Splits & Proxy Attribution")
    _add_bullets(s3, 0.82, 1.98, 5.55, 2.4, [
        ("Source", "Candanedo (2016), UCI Repository (CC BY 4.0)."),
        ("datatraining.txt", "8,143 rows (21.23% occupied) — fitting & CV tuning only."),
        ("datatest.txt (Test 1)", "2,665 rows (36.47% occupied) — independent validation."),
        ("datatest2.txt (Test 2)", "9,752 rows (21.01% occupied) — frozen held-out test."),
        ("Proxy Note", "Recorded in an office with photo ground truth; used as classroom proxy with 100% camera-free inference."),
    ], font_size=11)

    _add_card(s3, 6.85, 1.45, 5.85, 3.1, "Reproducible Preprocessing (ml/preprocessing.py)")
    _add_bullets(s3, 7.07, 1.98, 5.4, 2.4, [
        ("Data Quality", "0 missing values and 0 out-of-bounds readings across all 20,560 rows."),
        ("Time-Series Integrity", "Sorted chronologically; repeated consecutive sensor rows retained as valid steady-state observations."),
        ("No Schedule Leakage", "Timestamps & row IDs excluded from model inputs."),
        ("ASHRAE Psychrometrics", "Missing HumidityRatio derived via Magnus-Tetens formula at 101.325 kPa."),
    ], font_size=11)

    _add_card(s3, 0.6, 4.8, 12.1, 2.15, "End-to-End Data Flow")
    _add_bullets(s3, 0.82, 5.3, 11.6, 1.5, [
        ("Pipeline", "Raw Sensor Input → Schema & Physical Bounds Validation → ASHRAE HumidityRatio → StandardScaler (fit on train only) → Classifier → Appliance Controller → Energy Estimator."),
    ], font_size=13)

    # --- SLIDE 4: EDA & DATA VISUALIZATION (5 Marks · FDS-CO3) ---
    s4 = prs.slides.add_slide(blank)
    _set_bg(s4)
    _add_header(s4, "Evaluation 3 · Exploratory Data Analysis (FDS-CO3)", "Sensor Signals & Daily Occupancy Dynamics", 4)

    ts_img = CHARTS_DIR / "eda_representative_day_timeseries.png"
    if ts_img.exists():
        s4.shapes.add_picture(str(ts_img), Inches(0.6), Inches(1.45), width=Inches(7.35))

    _add_card(s4, 8.15, 1.45, 4.55, 5.55, "Key Computed EDA Findings")
    _add_bullets(s4, 8.37, 1.98, 4.1, 4.8, [
        ("Light (Strongest)", "Empty median 0.0 lux vs Occupied median 454.0 lux. Sunlight can still cause daytime false positives."),
        ("CO2 (2nd Strongest)", "Rises from 490 ppm (empty mean) to 1,038 ppm (occupied mean) via respiration; decays slowly after exit."),
        ("Temp & Humidity", "Weak alone due to outdoor weather & HVAC schedules."),
        ("Correlation ≠ Causation", "Combining all 5 sensors prevents single-sensor failure modes."),
    ], font_size=11)

    # --- SLIDE 5: FEATURE SELECTION & SCALING (5 Marks · MLB-CO1) ---
    s5 = prs.slides.add_slide(blank)
    _set_bg(s5)
    _add_header(s5, "Evaluation 4 · Feature Scaling & Preparation (MLB-CO1)", "StandardScaler & KNN Sensitivity Experiment", 5)

    knn_img = CHARTS_DIR / "knn_scaling_comparison.png"
    if knn_img.exists():
        s5.shapes.add_picture(str(knn_img), Inches(0.6), Inches(1.5), width=Inches(6.3))

    _add_card(s5, 7.15, 1.5, 5.55, 2.65, "Z-Score Standardization: z = (x − μ) / σ")
    _add_bullets(s5, 7.37, 2.02, 5.1, 2.0, [
        ("Leakage Prevention", "μ and σ fit exclusively on datatraining.txt via sklearn Pipeline."),
        ("Distance Dominance", "Unscaled CO2 (412–2028) & Light (0–1546) contribute 99.99% of Euclidean distance vs ~0% for HumidityRatio."),
    ], font_size=11)

    _add_card(s5, 7.15, 4.35, 5.55, 2.6, "Honest Empirical Finding (Test 1, k=15)", AMBER)
    _add_bullets(s5, 7.37, 4.85, 5.1, 2.0, [
        ("Unscaled vs Scaled", "Unscaled KNN achieved 95.87% F1 vs Scaled KNN 91.01% F1."),
        ("Why It Happened", "Unscaled variance implicitly down-weights Temperature & Humidity, which drift across days, favoring Light & CO2."),
    ], font_size=11)

    # --- SLIDE 6: ALGORITHM SELECTION & JUSTIFICATION (5 Marks · MLB-CO2) ---
    s6 = prs.slides.add_slide(blank)
    _set_bg(s6)
    _add_header(s6, "Evaluation 5 · Algorithm Selection (MLB-CO2)", "Comparing Three Interpretable Classifiers", 6)

    _add_card(s6, 0.6, 1.5, 3.85, 5.4, "1. Logistic Regression (Selected)")
    _add_bullets(s6, 0.82, 2.05, 3.4, 4.6, [
        ("Setup", "StandardScaler + LR (C=0.1, tuned via 5-fold TimeSeriesSplit)."),
        ("Performance", "97.14% F1 (Test 1) and 98.31% F1 (Test 2) with 99.32% recall."),
        ("Why Chosen", "Calibrated probabilities for controller uncertainty hold + transparent coefficients (Light +3.39, CO2 +1.54)."),
    ], font_size=11)

    _add_card(s6, 4.72, 1.5, 3.85, 5.4, "2. K-Nearest Neighbors")
    _add_bullets(s6, 4.94, 2.05, 3.4, 4.6, [
        ("Setup", "Euclidean distance, k=15 (tuned via TimeSeriesSplit)."),
        ("Performance", "Unscaled: 95.87% F1 (Test 1), 92.85% F1 (Test 2)."),
        ("Trade-off", "Intuitive non-parametric baseline, but O(N·d) prediction latency and sensitive to feature drift."),
    ], font_size=11)

    _add_card(s6, 8.85, 1.5, 3.85, 5.4, "3. Decision Tree")
    _add_bullets(s6, 9.07, 2.05, 3.4, 4.6, [
        ("Setup", "Gini impurity, max_depth=5, min_samples_leaf=10."),
        ("Performance", "62.67% F1 (Test 1) → 94.33% F1 (Test 2)."),
        ("Trade-off", "Scale-invariant & readable rules, but sharp axis-aligned splits can under-recall when day temperatures shift."),
    ], font_size=11)

    # --- SLIDE 7: IMPLEMENTATION, CONTROLLER & ENERGY (5 Marks) ---
    s7 = prs.slides.add_slide(blank)
    _set_bg(s7)
    _add_header(s7, "Evaluation 6 · Model Development & Implementation", "Intelligent Controller & Energy Savings", 7)

    _add_card(s7, 0.6, 1.5, 5.95, 5.4, "Deterministic Appliance Controller (ml/controller_service.py)")
    _add_bullets(s7, 0.82, 2.05, 5.5, 4.6, [
        ("5-Min Vacancy Delay", "Requires 300s continuous empty prediction before shutoff to avoid flickering."),
        ("AC Restart Lock", "Enforces 300s minimum off-time to protect HVAC compressors."),
        ("Uncertainty Hold", "Probabilities in [0.35, 0.65] maintain conservative ON state."),
        ("Failsafe & Override", "Invalid sensor readings disable auto-shutoff; manual override always wins; emergency circuits excluded."),
    ], font_size=12)

    _add_card(s7, 6.8, 1.5, 5.9, 2.55, "Mode 1: Theoretical Estimate (10 Classrooms)")
    _add_bullets(s7, 7.02, 2.02, 5.45, 1.9, [
        ("Assumptions", "10 LEDs (20W) + 2 ACs (1500W) = 3.2 kW/room · 3 empty hrs/day · ₹10/kWh."),
        ("Savings", "96.0 kWh/day · 2,496 kWh/mo (₹24,960/mo) · 29,952 kWh/yr."),
    ], font_size=11)

    _add_card(s7, 6.8, 4.3, 5.9, 2.6, "Mode 2: Dataset Replay (Test 2 · 162.52 hrs)")
    _add_bullets(s7, 7.02, 4.78, 5.45, 2.0, [
        ("Avoided Runtime", "126.40 hrs/room correctly turned OFF (only 0.10 hrs incorrect shutoff)."),
        ("Simulated Impact", "4,044.82 kWh / ₹40,448.18 across 10 rooms (estimates only, not utility bills)."),
    ], font_size=11)

    # --- SLIDE 8: EVALUATION, GENERALISATION & PRIVACY (5 Marks · MLB-CO5 & FDS-CO5) ---
    s8 = prs.slides.add_slide(blank)
    _set_bg(s8)
    _add_header(s8, "Evaluation 7 · Generalisation & Privacy Governance (MLB-CO5, FDS-CO5)", "Held-Out Test 2 Results & Responsible AI", 8)

    roc_img = CHARTS_DIR / "eval_roc_curves.png"
    if roc_img.exists():
        s8.shapes.add_picture(str(roc_img), Inches(0.6), Inches(1.5), width=Inches(6.6))

    _add_card(s8, 7.45, 1.5, 5.25, 2.65, "Held-Out Test 2 Generalisation (9,752 rows)")
    _add_bullets(s8, 7.67, 2.02, 4.8, 2.0, [
        ("Logistic Regression", "99.28% Acc · 97.32% Prec · 99.32% Rec · 98.31% F1 (+1.17 pp vs Test 1)."),
        ("Simple Reflex Agent", "80.73% Acc · 52.17% Prec · 68.50% F1 (−21.90 pp drop)."),
    ], font_size=11)

    _add_card(s8, 7.45, 4.35, 5.25, 2.6, "Privacy Policy Safeguards (FDS-CO5)")
    _add_bullets(s8, 7.67, 4.85, 4.8, 2.0, [
        ("Timetable Isolation", "Strictly bans joining occupancy logs with faculty schedules or HR records."),
        ("Retention & Access", "Proposed 24h raw telemetry purge, 90d aggregated stats, RBAC & encryption."),
    ], font_size=11)

    # --- SLIDE 9: LIVE DEMO, VERIFICATION & CONCLUSION (5 Marks) ---
    s9 = prs.slides.add_slide(blank)
    _set_bg(s9)
    _add_header(s9, "Evaluation 8 · Documentation, Demo & Viva", "Live Streamlit App & Quality Verification", 9)

    _add_card(s9, 0.6, 1.5, 6.0, 5.4, "8-Page Standalone Streamlit Application")
    _add_bullets(s9, 0.82, 2.05, 5.55, 4.6, [
        ("Live URL", "https://m5ik3v4edzz278dcn3zkee.streamlit.app/"),
        ("Interactive Pages", "Overview, Live Prediction, Sensor Analytics, Model Intelligence, Agent Lab, Energy Intelligence, Privacy & Ethics, Project Info."),
        ("Live Demo Flow", "Test Occupied/Unoccupied presets → Trigger Daylight Empty Room Trap in Agent Lab → Inspect Mode 1 & Mode 2 savings."),
    ], font_size=12)

    _add_card(s9, 6.85, 1.5, 5.85, 2.6, "Automated Quality & Academic Deliverables")
    _add_bullets(s9, 7.07, 2.02, 5.4, 1.9, [
        ("Testing", "14/14 Pytest + Streamlit AppTest tests passing across all 8 pages."),
        ("Deliverables", "Executed EDA & Model Notebooks, Agent Note, Privacy Policy, Report & 42 Viva Q&As."),
    ], font_size=11)

    _add_card(s9, 6.85, 4.35, 5.85, 2.55, "Limitations & Future Scope")
    _add_bullets(s9, 7.07, 4.85, 5.4, 1.9, [
        ("Limitations", "Office dataset proxy; software-simulated relays; local demo lacks RBAC."),
        ("Future Scope", "Calibrate on real college classroom IoT nodes (ESP32 + SCD41 CO2) & BACnet/Modbus relays."),
    ], font_size=11)

    OUT_PPT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(OUT_PPT))
    return OUT_PPT


if __name__ == "__main__":
    out = build_presentation()
    print(f"Presentation saved to: {out}")
