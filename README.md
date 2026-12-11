# SENSE — Privacy-First Occupancy Intelligence

> **Understand spaces. Not identities.**  
> B.Tech CSE Semester VII Case Study (Foundations of AI, ML & DS + ML Model Building)

**Live App:** https://m5ik3v4edzz278dcn3zkee.streamlit.app/

SENSE is a standalone **Streamlit** + **Machine Learning** application that detects classroom occupancy from environmental sensors (`Temperature`, `Humidity`, `Light`, `CO2`, `HumidityRatio`) without cameras, microphones, or personal identification, and simulates intelligent lighting/HVAC control and energy savings.

## Dataset Attribution & Proxy Note
- **Dataset:** Candanedo, L. (2016). *Occupancy Detection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N (CC BY 4.0)
- **Splits:** `datatraining.txt` (8,143 rows), `datatest.txt` (2,665 rows), `datatest2.txt` (9,752 rows).
- **Proxy & Privacy Note:** The original UCI dataset was collected in an office room with ground-truth labels captured via timestamped photographs. SENSE uses it strictly as a proxy for classroom occupancy; our inference and proposed deployment are **100% camera-free**.

## Quick Start

### 1. Install Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Streamlit App Locally
```bash
streamlit run streamlit_app.py
```

### 3. Reproduce ML Training, Notebooks & Tests
```bash
python -m ml.eda
python -m ml.train_and_evaluate
python -m ml.generate_notebooks
pytest -v
```

## Project Structure
- `streamlit_app.py` — 8-page Streamlit dashboard (Overview, Live Prediction, Sensor Analytics, Model Intelligence, Agent Lab, Energy Intelligence, Privacy & Ethics, Project Information)
- `requirements.txt` — Python dependencies for local & Streamlit Cloud deployment
- `.streamlit/config.toml` — Streamlit theme and headless server config
- `occupancy+detection/` — Original raw UCI dataset files (untouched)
- `ml/` — Preprocessing, EDA, AI agents, training/evaluation, controller, energy estimator, schemas, and notebook generator
- `notebooks/` — Executed Jupyter notebooks (`01_eda_occupancy_detection.ipynb`, `02_model_building_and_evaluation.ipynb`)
- `artifacts/` — Saved Joblib pipelines, JSON metrics, EDA analytics, and Matplotlib charts
- `tests/` — Pytest + Streamlit AppTest suite
- `docs/` — Agent Design Note, Privacy Policy Draft, Project Report, Complete Study & Viva Guide
