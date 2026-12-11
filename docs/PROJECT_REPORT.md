# SENSE — Complete Academic Project Report

## 1. Executive Summary
**SENSE — Privacy-First Occupancy Intelligence** demonstrates how a college campus can reduce wasted classroom electricity without installing invasive cameras or microphones. Using the UCI Occupancy Detection dataset (`datatraining.txt`, `datatest.txt`, `datatest2.txt`) as a documented classroom proxy, SENSE trains and evaluates interpretable Machine Learning classifiers, compares a Simple Reflex Agent against a Learning Agent, simulates a failsafe-aware appliance controller, and estimates theoretical and dataset-replayed energy savings.

## 2. Dataset & Proxy Attribution
- **Dataset:** Candanedo, L. (2016). *Occupancy Detection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N (CC BY 4.0).
- **Splits:**
  - `datatraining.txt`: **8,143** rows (`2015-02-04` to `2015-02-10`), **21.23%** occupied.
  - `datatest.txt` (Test 1): **2,665** rows (`2015-02-02` to `2015-02-04`), **36.47%** occupied.
  - `datatest2.txt` (Test 2 Held-Out): **9,752** rows (`2015-02-11` to `2015-02-18`), **21.01%** occupied.
- **Proxy & Camera-Free Note:** The original UCI dataset was collected in an office with ground-truth labels captured via timestamped photographs. SENSE uses it strictly as a proxy for classroom occupancy; our inference and proposed deployment are **100% camera-free**.

## 3. System Architecture
`Environmental Sensor Readings` → `Data Ingestion & Schema Validation` → `ASHRAE HumidityRatio Derivation (if omitted)` → `StandardScaler (fit on training only)` → `ML Classification (LR / KNN / DT)` → `Intelligent Appliance Controller (5-min vacancy delay, AC restart lock, sensor failsafe)` → `Energy Savings Estimator` → `Streamlit Dashboard (streamlit_app.py)`.

## 4. Machine Learning & Generalisation Results

### Test 1 (Independent Validation)
| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9786** | 0.9472 | **0.9969** | **0.9714** | 0.9927 |
| **KNN (Unscaled, k=15)** | 0.9696 | 0.9495 | 0.9681 | 0.9587 | 0.9854 |
| **KNN (Scaled, k=15)** | 0.9381 | **0.9676** | 0.8591 | 0.9101 | 0.9739 |
| **Decision Tree (depth=5)** | 0.7966 | 0.9479 | 0.4681 | 0.6267 | 0.8406 |
| **Simple Reflex Agent** | 0.9227 | 0.8262 | 0.9979 | 0.9040 | — |

### Test 2 (Frozen Held-Out Generalisation)
| Model | Accuracy | Precision | Recall | F1 Score | Δ F1 (pp) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.9928** | **0.9732** | **0.9932** | **0.9831** | **+1.17** |
| **KNN (Unscaled, k=15)** | 0.9679 | 0.8732 | 0.9912 | 0.9285 | -3.02 |
| **KNN (Scaled, k=15)** | 0.9293 | 0.8263 | 0.8404 | 0.8333 | -7.68 |
| **Decision Tree (depth=5)** | 0.9769 | 0.9760 | 0.9126 | 0.9433 | +31.66 |
| **Simple Reflex Agent** | 0.8073 | 0.5217 | 0.9971 | 0.6850 | -21.90 |

### Key Analytical Findings
1. **Deployment Model:** **Logistic Regression** (`StandardScaler` + `C=0.1`) is selected for deployment because it achieves the highest F1 on both Test 1 (**97.14%**) and held-out Test 2 (**98.31%**), maintains >99.3% occupied-class recall, outputs calibrated probabilities, and is fully interpretable via 5 standardized coefficients.
2. **Feature Scaling (MLB-CO1):** Standardizing equalizes Euclidean distance contributions across sensors. Interestingly, unscaled KNN outperformed scaled KNN on Test 1 and Test 2 because `Light` and `CO2` have orders-of-magnitude larger numeric ranges and carry the strongest occupancy signal, whereas `Temperature` and `Humidity` exhibit cross-day distribution drift.
3. **Energy Estimation:** Under default assumptions (10 classrooms, 3.2 kW/room, 3 empty hrs/day, ₹10/kWh), theoretical savings are **96.0 kWh/day**, **2,496.0 kWh/month** (₹24,960/month), and **29,952.0 kWh/year** (₹2,99,520/year). Replaying Test 2 (162.52 monitored hours) yields **126.40 hours** of correctly avoided runtime per room.

