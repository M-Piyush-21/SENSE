# SENSE — Complete Scratch-to-Advanced Study, Presentation & Viva Guide

> **Live Deployed App:** https://m5ik3v4edzz278dcn3zkee.streamlit.app/  
> **Project Title:** SENSE — Privacy-First Occupancy Intelligence (*"Understand spaces. Not identities."*)  
> **Course:** B.Tech CSE Semester VII — Foundations of AI, ML & DS (FDS) + ML Model Building (MLB)

---

## First: Why Does the Streamlit UI Look Different From the React UI?
We built **two frontends** on top of the **exact same ML brain**:
1. **React + FastAPI Version (`frontend/` + `backend/`):** Runs locally as two separate servers (Node/Vite for React UI + Python/FastAPI for ML APIs).
2. **Streamlit Version (`streamlit_app.py`):** Runs everything in **one pure Python process**, which is why it deploys directly on Streamlit Community Cloud (`https://m5ik3v4edzz278dcn3zkee.streamlit.app/`) with zero extra servers.

**Important:** Both UIs call the exact same Python functions (`ml/` and `backend/app/services/`), use the exact same saved `.joblib` models, and produce the exact same predictions, controller decisions, and energy savings. Only the visual presentation framework (Streamlit widgets vs React/Tailwind) is different.

---

## How the Whole Project Works (1-Minute Big Picture)
Imagine a college classroom with lights and two air conditioners. Instead of putting a **camera** inside the room (which faculty and students reject for privacy), we read **5 physical room measurements**:
1. **Temperature** (°C)
2. **Humidity** (%)
3. **Light** (lux)
4. **CO2** (ppm)
5. **HumidityRatio** (water vapor in air)

Our system feeds those 5 numbers into a trained **Machine Learning model** (`Logistic Regression`), which outputs `Occupied (1)` or `Unoccupied (0)` along with a confidence probability. Then an **Intelligent Appliance Controller** waits for a 5-minute continuous vacancy delay (so lights don't flicker if someone steps out for 30 seconds) before recommending shutoff, and the **Energy Estimator** calculates how much electricity (kWh) and money (₹) the campus saves.

---

## Section-by-Section Guide Mapped to Your 40-Mark Rubric

### 1. Problem Definition and Understanding (5 Marks)
- **What is the problem?** Classrooms waste electricity when lights and ACs stay ON in empty rooms.
- **Why not cameras?** Cameras record faces, clothing, and behavior, creating surveillance concerns and faculty objections.
- **Why not Wi-Fi tracking?** Tracking phone MAC addresses still identifies individuals and misses people whose Wi-Fi is off.
- **Our solution (Privacy-First):** Use aggregate environmental sensors that measure room physics, not people's identities.
- **Course Outcome FDS-CO1 (Agents & Environments):**
  - **Simple Reflex Agent:** Uses fixed `if-else` rules (`Light > 350 lux` OR `CO2 > 750 ppm` → Occupied). Fails when sunlight enters an empty room or CO2 lingers after class.
  - **Learning Agent:** Has 4 parts:
    1. *Performance Element:* Trained ML model (`Logistic Regression`).
    2. *Critic:* Compares predictions against human-verified labels (`0` or `1`).
    3. *Problem Generator:* Flags uncertain predictions (`0.35 <= P <= 0.65`) for human verification.
    4. *Learning Element:* Retrains cleanly on `datatraining.txt` + anonymized verified feedback (never touches test sets).
  - **PEAS Framework:**
    - **P (Performance):** Accuracy, Occupied-class Recall (don't turn off lights on students!), Energy saved, Comfort, Privacy.
    - **E (Environment):** Classrooms (Partially Observable, Dynamic, Sequential, Stochastic, Continuous).
    - **A (Actuators):** Simulated Lighting relay, Simulated HVAC controller, Manual override switch.
    - **S (Sensors):** Temperature, Humidity, Light, CO2, HumidityRatio.

---

### 2. Data Collection, Exploration and Preprocessing (5 Marks)
- **Dataset Used:** UCI Occupancy Detection Dataset by Luis Candanedo (2016), CC BY 4.0 license (`https://doi.org/10.24432/C5X01N`).
- **Honest Proxy & Privacy Note:** The original dataset was recorded in an office room where ground-truth labels were captured using timestamped photographs. We use it strictly as a **proxy for classroom occupancy**; our deployed inference is **100% camera-free**.
- **Three Separate Chronological Files (`occupancy+detection/`):**
  - `datatraining.txt`: **8,143 rows** (`2015-02-04` to `2015-02-10`), **21.23%** occupied (1,729 occupied / 6,414 empty).
  - `datatest.txt` (Test 1): **2,665 rows** (`2015-02-02` to `2015-02-04`), **36.47%** occupied (972 / 1,693).
  - `datatest2.txt` (Test 2 Held-Out): **9,752 rows** (`2015-02-11` to `2015-02-18`), **21.01%** occupied (2,049 / 7,703).
- **Preprocessing Steps (`ml/preprocessing.py`):**
  1. Load CSV and validate all 7 expected columns (`date`, 5 sensors, `Occupancy`).
  2. Convert `date` to `datetime` and sort chronologically.
  3. Check missing values (**0 missing** across all 3 files) and physical sensor bounds (**0 invalid**).
  4. **Keep repeated sensor rows** (e.g., 867 in training) because consecutive identical readings in minute-by-minute time-series data are valid steady-state measurements.
  5. Exclude `date` and row IDs from model inputs so the model learns physics, not office clock schedules.
  6. If a user omits `HumidityRatio` in Live Prediction, compute it using the **ASHRAE Magnus-Tetens psychrometric formula** from Temperature and Humidity.

---

### 3. Exploratory Data Analysis and Data Visualization (5 Marks) — *FDS-CO3*
Look at `notebooks/01_eda_occupancy_detection.ipynb` and the **Sensor Analytics** page:
- **Which sensors separate Occupied vs Empty rooms best?**
  1. **Light (strongest):** Empty median = `0.0 lux` (mean `27.8 lux`) vs Occupied median = `454.0 lux` (mean `459.9 lux`).
  2. **CO2 (second strongest):** Empty mean = `490.3 ppm` vs Occupied mean = `1,037.7 ppm` (human respiration).
  3. **Temperature & Humidity:** Moderate/weak alone because outdoor weather and HVAC schedules affect them.
- **Important Real-World Insights (Great for Viva!):**
  - *Why does CO2 stay high after people leave?* Gas dissipates gradually depending on room ventilation.
  - *Why can Light be misleading alone?* Sunlight through windows can push Light above 350 lux in an empty room.
  - *Correlation vs Causation:* Light and Occupancy are strongly correlated, but turning on a light doesn't create people—people turn on lights (and sunlight can break that correlation). That's why combining all 5 sensors is essential!

---

### 4. Feature Selection and Data Preparation (5 Marks) — *MLB-CO1*
- **Selected Features (5):** `Temperature`, `Humidity`, `Light`, `CO2`, `HumidityRatio`.
- **Preventing Data Leakage:**
  - `StandardScaler` computes mean ($\mu$) and standard deviation ($\sigma$) **exclusively on `datatraining.txt`**, then applies $z = \frac{x - \mu}{\sigma}$ to Test 1 and Test 2 using Scikit-learn `Pipeline`.
  - Hyperparameter tuning uses 5-fold `TimeSeriesSplit` inside `datatraining.txt` (never random shuffling, which would leak adjacent minutes!).
- **Why Feature Scaling Matters (and our honest KNN finding!):**
  - In raw units, `CO2` spans `412–2028` and `Light` spans `0–1546`, whereas `HumidityRatio` spans `0.0027–0.0065`.
  - In an actual training pair, `CO2 + Light` account for **99.99%** of unscaled Euclidean distance, while `HumidityRatio` accounts for nearly **0%**.
  - **Surprising Honest Result:** Unscaled KNN (`k=15`) scored **96.96% accuracy / 95.87% F1** on Test 1, while Scaled KNN scored **93.81% accuracy / 91.01% F1**. Why? Because `Light` and `CO2` are the strongest predictors, unscaled variance accidentally acts like helpful feature weighting that ignores cross-day `Temperature`/`Humidity` drift! This proves you must always test scaling empirically rather than assuming it always helps.

---

### 5. Machine Learning Algorithm Selection and Justification (5 Marks) — *MLB-CO2*
We trained and compared **3 ML classifiers** (+ 1 rule-based Reflex Agent):
1. **Logistic Regression (`StandardScaler`, `C=0.1`):**
   - *How it works:* Computes a weighted sum of standardized features and passes it through a sigmoid function to output $P(\text{Occupied})$.
   - *Why chosen for deployment:* Highest F1 on both Test 1 (**97.14%**) and Test 2 (**98.31%**), >99.3% occupied recall, calibrated probabilities (needed for our controller's uncertainty hold `[0.35, 0.65]`), fast inference, and transparent coefficients (`Light = +3.39`, `CO2 = +1.54`).
2. **K-Nearest Neighbors (`k=15`, Euclidean distance):**
   - *How it works:* Classifies a point by majority vote of its 15 closest training neighbors.
   - *Pros/Cons:* Non-parametric, intuitive; slower at prediction time ($O(N \cdot d)$) and sensitive to feature scaling/drift.
3. **Decision Tree (`max_depth=5`, `min_samples_leaf=10`, Gini impurity):**
   - *How it works:* Learns `if-else` threshold splits.
   - *Pros/Cons:* Scale-invariant and human-readable rules; can overfit specific training thresholds (dropped to 46.81% recall on Test 1, then jumped to 91.26% on Test 2).

---

### 6. Model Development and Implementation (5 Marks)
- **Code Modularity:**
  - `ml/preprocessing.py`: Loading, schema validation, quality checks, ASHRAE `HumidityRatio`, `StandardScaler`.
  - `ml/agents.py`: `SimpleReflexAgent` + 4-part `LearningAgent`.
  - `ml/train_and_evaluate.py`: `TimeSeriesSplit` tuning, training, scaling experiment, sensor ablation, threshold analysis, and saving `.joblib` pipelines.
  - `backend/app/services/controller_service.py`: Deterministic state machine with **5-min vacancy delay**, **5-min AC compressor restart lock**, **manual override**, and **sensor-fault failsafe** (never turns off lights on bad sensor data).
  - `backend/app/services/energy_service.py`:
    - *Mode 1 (Theoretical):* 10 rooms × 3.2 kW/room × 3 empty hrs/day = **96.0 kWh/day** (**₹960/day**, **₹24,960/month**, **₹2,99,520/year** at ₹10/kWh).
    - *Mode 2 (Dataset Replay on Test 2, 162.52 hrs):* **126.40 avoided hours/room** (**4,044.82 kWh / ₹40,448.18** across 10 rooms), with only **0.10 hrs** incorrect shutoff.

---

### 7. Model Evaluation, Performance Metrics and Validation (5 Marks) — *MLB-CO5*
We froze all hyperparameters and selected `Logistic Regression` **before** touching `datatest2.txt`:

| Model | Test 1 Acc | Test 1 Rec | Test 1 F1 | Test 2 Acc | Test 2 Rec | Test 2 F1 | Test 2 Δ F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **97.86%** | **99.69%** | **97.14%** | **99.28%** | **99.32%** | **98.31%** | **+1.17 pp** |
| **KNN (Unscaled)** | 96.96% | 96.81% | 95.87% | 96.79% | 99.12% | 92.85% | -3.02 pp |
| **KNN (Scaled)** | 93.81% | 85.91% | 91.01% | 92.93% | 84.04% | 83.33% | -7.68 pp |
| **Decision Tree** | 79.66% | 46.81% | 62.67% | 97.69% | 91.26% | 94.33% | +31.66 pp |
| **Simple Reflex Agent** | 92.27% | 99.79% | 90.40% | 80.73% | 99.71% | 68.50% | -21.90 pp |

- **Why Accuracy Alone Is Not Enough:** If a room is empty 79% of the time, a dummy model predicting "always empty" gets 79% accuracy! We prioritize **Occupied-class Recall** (avoiding False Negatives that turn off lights on students) and **F1 Score** (balancing Recall and Precision so we don't waste energy with False Positives like the Reflex Agent's 1,874 FPs on Test 2).

---

### 8. Documentation, Demonstration and Viva (5 Marks) — *FDS-CO5*
- **Live Demo Flow (Show This in Your Presentation!):**
  1. Open `https://m5ik3v4edzz278dcn3zkee.streamlit.app/`.
  2. Start on **Overview** — explain the 5 camera-free sensors, selected model, and monthly savings.
  3. Go to **Live Prediction** — click `Occupied Preset` (shows Occupied ~99%+, Lights/HVAC ON), then `Unoccupied Preset` (shows Unoccupied, Eligible OFF), then clear `HumidityRatio` to show ASHRAE auto-computation.
  4. Go to **Agent Lab** — click `Daylight Empty Room Trap` (`Light=420, CO2=450`) to show the **Simple Reflex Agent** failing (predicts Occupied!) while the **Learning Agent** correctly predicts Unoccupied!
  5. Go to **Model Intelligence** — show Test 1 vs Test 2 table and the KNN scaling finding.
  6. Go to **Energy Intelligence** & **Privacy & Ethics** — show Mode 1 & Mode 2 savings and explain the **timetable-linkage risk** (why raw data must be purged in 24h and never joined with faculty schedules).
- **Automated Tests:** All **15 Pytest tests** (including `AppTest` across all 8 Streamlit pages) pass.
- **Additional Viva Q&As:** See [VIVA_PREPARATION.md](file:///Users/mahajanpiyush/Desktop/SENSE/docs/VIVA_PREPARATION.md) for 42 ready-to-answer viva questions.

