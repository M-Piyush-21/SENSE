# SENSE — Viva Preparation Guide (42 Q&As)

### 1. Project Motivation & Problem Statement
1. **What problem does SENSE solve?** It detects whether a classroom is occupied or empty using environmental sensors so lights and ACs can be turned off in empty rooms without using cameras.
2. **Why is the project necessary?** Classrooms often remain lit and air-conditioned when empty, wasting electricity, while faculty and students reject CCTV cameras due to privacy concerns.
3. **Why was the UCI Occupancy Detection dataset selected?** It provides 20,560 real-world, minute-level readings of Temperature, Humidity, Light, CO2, and HumidityRatio with binary occupancy ground truth across three distinct chronological splits.
4. **Is the dataset from a classroom?** No—it was recorded in an office room and is explicitly documented as a proxy for classroom occupancy. Real classroom deployment would require local calibration.
5. **How were ground-truth labels collected in the original dataset, and how does SENSE differ?** Candanedo (2016) used timestamped photographs for ground truth. SENSE's inference and proposed deployment are 100% camera-free.

### 2. Sensors & Features
6. **What does each of the 5 features measure?** Temperature (°C), Relative Humidity (%), Light intensity (lux), CO2 concentration (ppm), and HumidityRatio (kg water vapor per kg dry air).
7. **What is occupancy detection?** A binary classification task predicting `0` (Unoccupied) or `1` (Occupied) from sensor readings.
8. **What is binary classification and supervised learning?** Supervised learning trains a model on labeled examples `(X, y)`. Binary classification predicts one of two discrete classes (`0` or `1`).
9. **Why are timestamps and row IDs excluded from model inputs?** Using timestamps as features would cause the model to memorize office schedules (e.g., "9 AM = occupied") rather than learning physical sensor patterns.
10. **How is `HumidityRatio` handled if a user omits it in Live Prediction?** `ml/model_service.py` computes it automatically using the ASHRAE Magnus-Tetens psychrometric formula from Temperature and Relative Humidity at 101.325 kPa.

### 3. Exploratory Data Analysis (FDS-CO3)
11. **What is EDA?** Exploratory Data Analysis summarizes dataset dimensions, data types, missing values, distributions, time-series trends, and feature correlations before modeling.
12. **Which sensor provides the strongest separation?** Light intensity (`r` strongest), followed by CO2 concentration.
13. **Why does CO2 rise during occupancy and stay elevated after people leave?** Human respiration emits CO2; after occupants exit, CO2 decays gradually depending on room ventilation rate.
14. **How can natural sunlight affect light-based detection?** Bright daylight through windows can push Light above 350 lux in an empty room, causing false positives for simple threshold rules.
15. **How can HVAC/ventilation affect CO2?** Strong fresh-air ventilation dilutes CO2 even when people are present, reducing standalone CO2 reliability.
16. **Why are Temperature and Humidity unreliable individually?** Both depend heavily on outdoor weather and HVAC schedules rather than occupancy alone.
17. **What is the difference between correlation and causation?** Correlation measures statistical co-movement (e.g., Light and Occupancy), whereas causation means one variable physically drives the other.
18. **Why did we keep repeated sensor rows instead of dropping duplicates?** Consecutive identical sensor readings in minute-by-minute time-series data are valid steady-state observations.

### 4. AI Agents (FDS-CO1)
19. **What is an AI agent?** An entity that perceives its environment through sensors and acts upon it through actuators to maximize a performance measure.
20. **What is our PEAS framework?** Performance (accuracy, occupied recall, energy savings, comfort, privacy), Environment (classrooms), Actuators (simulated lights, HVAC, manual override), Sensors (Temp, Humidity, Light, CO2, HumidityRatio).
21. **Why is the classroom environment partially observable, dynamic, sequential, stochastic, and continuous?** Sensors don't see people directly (partially observable), conditions change continuously (dynamic, continuous), past actions affect future comfort/CO2 (sequential), and weather/arrivals are random (stochastic).
22. **How does the Simple Reflex Agent work?** Fixed rules derived from training percentiles: `Light > 350` lux or `CO2 > 750` ppm → Occupied; else Unoccupied.
23. **How does the Learning Agent work?** It has 4 parts: Performance Element (Logistic Regression), Critic (compares predictions to verified labels), Problem Generator (flags uncertain probabilities `0.35–0.65`), and Learning Element (controlled retraining on verified feedback).
24. **Does the Learning Agent retrain automatically on every prediction?** No—it only retrains when explicitly triggered using human-verified, anonymized feedback.

### 5. Feature Scaling & ML Models (MLB-CO1, MLB-CO2, MLB-CO5)
25. **What is feature scaling and how does `StandardScaler` work?** It standardizes each feature using $z = (x - \mu) / \sigma$, where $\mu$ and $\sigma$ are computed exclusively on `datatraining.txt`.
26. **Why is KNN sensitive to feature scaling?** KNN uses Euclidean distance; unscaled features with large numeric ranges (`CO2`: 400–2000, `Light`: 0–1500) dominate tiny-range features (`HumidityRatio`: ~0.004).
27. **Why did unscaled KNN outperform scaled KNN on Test 1 & Test 2?** Because `Light` and `CO2` are the strongest occupancy signals; unscaled variance implicitly down-weights `Temperature` and `Humidity`, which drift across days.
28. **Why are Decision Trees insensitive to feature scaling?** Trees split on single-feature thresholds (`Light <= 362.5`), which are invariant to monotonic linear scaling.
29. **How does Logistic Regression work?** It computes a weighted linear combination of standardized features and passes it through a sigmoid function to output $P(\text{Occupied})$.
30. **How does a Decision Tree work?** It recursively splits data using Gini impurity to create interpretable `if-else` rules.
31. **What are hyperparameters, and how did we tune them?** Settings chosen before training (`k=15` for KNN, `C=0.1` for LR, `max_depth=5, min_samples_leaf=10` for DT), tuned via 5-fold `TimeSeriesSplit` on `datatraining.txt`.
32. **What is data leakage, and how did we prevent it?** Leakage happens when test data influences training or scaling. We fit `StandardScaler` only on `datatraining.txt`, used chronological CV, and froze all configs before touching `datatest2.txt`.
33. **What is overfitting vs generalisation?** Overfitting memorizes training noise and fails on new data; generalisation is strong performance on unseen data (`datatest2.txt`).
34. **What do Accuracy, Precision, Recall, F1, and Confusion Matrix mean?** Accuracy = overall correctness; Precision = true occupied / predicted occupied; Recall = true occupied / actual occupied; F1 = harmonic mean of Precision & Recall; Confusion Matrix breaks down TN, FP, FN, TP.
35. **Why do False Negatives matter most here?** A False Negative predicts an occupied classroom is empty, risking turning off lights/AC while students are inside.
36. **Why was Logistic Regression selected for deployment?** Highest F1 on Test 1 (97.14%) and Test 2 (98.31%), >99.3% occupied recall, calibrated probabilities, and transparent coefficients.

### 6. System, Controller, Energy & Privacy (FDS-CO5)
37. **How does the Streamlit UI communicate with the ML models?** `streamlit_app.py` imports `ml/model_service.py`, `ml/controller_service.py`, `ml/energy_service.py`, and `ml/analytics_service.py` directly in Python and caches the loaded `.joblib` pipelines with `@st.cache_resource`.
38. **How does the Intelligent Appliance Controller prevent rapid switching?** It enforces a configurable 5-minute (300s) continuous vacancy delay before shutoff and a 5-minute minimum AC compressor restart interval.
39. **What happens if a sensor sends invalid or missing data?** Validation rejects bad inputs with HTTP 422, and the controller enters a failsafe state that disables automatic shutdown.
40. **How are energy savings calculated?** $\text{Energy (kWh)} = \text{Power (kW)} \times \text{Avoided Hours} \times \text{Rooms}$, and $\text{Cost} = \text{Energy} \times \text{Tariff}$. Mode 2 replays actual dataset timestamps while skipping gaps > 5 minutes.
41. **What privacy risks still exist even without cameras?** Combining room-level occupancy timestamps with faculty timetables could indirectly reveal when an instructor arrived or left.
42. **What are the main limitations of this prototype?** It uses an office dataset as a classroom proxy, simulates appliances in software rather than controlling physical relays, and lacks institutional RBAC/encryption in local demo mode.

