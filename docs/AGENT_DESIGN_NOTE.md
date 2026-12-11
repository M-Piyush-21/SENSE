# SENSE — AI Agent Design Note (FDS-CO1)

## 1. Introduction
SENSE models classroom occupancy detection as an intelligent agent problem. Rather than relying on cameras or microphones, the agent perceives room physics (Temperature, Relative Humidity, Light Intensity, CO2 Concentration, and HumidityRatio) and decides whether lighting and HVAC systems should remain active or enter energy-saving shutoff.

## 2. PEAS Framework

| Component | Specification in SENSE |
| :--- | :--- |
| **Performance Measure (P)** | Occupancy classification accuracy, **occupied-class recall** (minimizing false-negative shutoffs while students are present), energy savings (kWh), occupant comfort, and strict privacy preservation. |
| **Environment (E)** | College classrooms, ambient weather/sunlight, occupants, lighting circuits, and HVAC units. |
| **Actuators (A)** | Simulated classroom lighting relay, simulated HVAC controller (with minimum restart interval), and manual override switch. |
| **Sensors (S)** | Temperature (°C), Relative Humidity (%), Light (lux), CO2 (ppm), and HumidityRatio (kg/kg). |

### Environment Classification
- **Partially Observable:** Sensors measure aggregate physical effects (CO2, lux, temperature), not the exact count or identity of people. Sunlight or residual CO2 can mimic occupancy.
- **Dynamic:** Indoor temperature, CO2, and daylight change continuously even if the agent is idle.
- **Sequential:** Current actions (e.g., turning off HVAC) affect future thermal comfort and compressor restart locks, and CO2 decays over time after occupants leave.
- **Stochastic:** Weather, door openings, window blinds, and occupant arrivals introduce randomness.
- **Continuous:** All five sensor inputs are continuous real-valued measurements.

## 3. Agent Architectures

### A. Simple Reflex Agent
- **Mechanism:** Condition–action rules derived strictly from `datatraining.txt` percentiles:
  - **Rule 1:** If `Light > 350.0` lux → Predict **Occupied (1)**.
  - **Rule 2:** Else if `CO2 > 750.0` ppm → Predict **Occupied (1)**.
  - **Default:** Predict **Unoccupied (0)**.
- **Limitations:** Does not learn or adapt; triggers false positives during sunny unoccupied afternoons (`Light > 350`) and after classes end when `CO2` remains elevated (`> 750 ppm`) before ventilation clears the room.

### B. Learning Agent
1. **Performance Element:** Trained Scikit-learn `Pipeline` (`StandardScaler` + `LogisticRegression`, `C=0.1`) using all 5 standardized features jointly.
2. **Critic:** Evaluates predictions against human-verified occupancy labels (`0` or `1`), categorizing errors into False Negatives (comfort risk) and False Positives (energy waste).
3. **Problem Generator:** Flags uncertain predictions where $0.35 \le P(\text{Occupied}) \le 0.65$ or out-of-distribution sensor readings for optional human verification.
4. **Learning Element:** Controlled retraining workflow (`LearningAgent.controlled_retrain`) that combines `datatraining.txt` with anonymized verified feedback (`artifacts/feedback/verified_feedback.jsonl`). It never retrains on unverified predictions and never touches held-out test sets.

## 4. Empirical Performance Comparison

| Metric | Simple Reflex (Test 1) | Learning Agent LR (Test 1) | Simple Reflex (Test 2) | Learning Agent LR (Test 2) |
| :--- | :---: | :---: | :---: | :---: |
| **Accuracy** | 92.27% | **97.86%** | 80.73% | **99.28%** |
| **Precision** | 82.62% | **94.72%** | 52.17% | **97.32%** |
| **Recall (Occupied)** | **99.79%** | 99.69% | **99.71%** | 99.32% |
| **F1 Score** | 90.40% | **97.14%** | 68.50% | **98.31%** |
| **False Positives** | 204 | **54** | 1,874 | **56** |
| **False Negatives** | **2** | 3 | **6** | 14 |

## 5. Justification
While the Simple Reflex Agent achieves high recall, its rigid single-sensor thresholds produce **1,874 false positives** on held-out Test 2 (52.17% precision), leaving lights/HVAC running unnecessarily in empty rooms. The Learning Agent combines all 5 sensors to achieve **98.31% F1** on Test 2 with **99.32% recall**, making it far superior for both comfort and energy savings.

