# SENSE — Privacy-First Occupancy Intelligence

> **Understand spaces. Not identities.**  
> B.Tech CSE Semester VII Case Study (Foundations of AI, ML & DS + ML Model Building)

SENSE is a complete, end-to-end Machine Learning and Full-Stack application that detects classroom occupancy from environmental sensors (`Temperature`, `Humidity`, `Light`, `CO2`, `HumidityRatio`) without cameras, microphones, or personal identification, and simulates intelligent lighting/HVAC control and energy savings.

## Dataset Attribution & Proxy Note
- **Dataset:** Candanedo, L. (2016). *Occupancy Detection*. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N (CC BY 4.0)
- **Splits:** `datatraining.txt` (8,143 rows), `datatest.txt` (2,665 rows), `datatest2.txt` (9,752 rows).
- **Proxy & Privacy Note:** The original UCI dataset was collected in an office room with ground-truth labels captured via timestamped photographs. SENSE uses it strictly as a proxy for classroom occupancy; our inference and proposed deployment are **100% camera-free**.

## Quick Start

### 1. Python Environment & ML Pipeline
```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt

# Reproduce EDA, model training, evaluation, and executed notebooks
python -m ml.eda
python -m ml.train_and_evaluate
python -m ml.generate_notebooks
```

### 2. Run Automated Tests
```bash
pytest -v
```

### 3. Start Backend & Frontend
Terminal 1 (FastAPI Backend on `http://localhost:8000`, Swagger docs at `http://localhost:8000/docs`):
```bash
uvicorn backend.app.main:app --reload --port 8000
```

Terminal 2 (React Frontend on `http://localhost:5173`):
```bash
cd frontend
npm install
npm run dev
```

Or run both together on macOS/Linux:
```bash
./start.sh
```

## Project Structure
- `occupancy+detection/` — Original raw UCI dataset files (untouched)
- `ml/` — Reproducible preprocessing, EDA, AI agents, training/evaluation, notebook builder
- `backend/` — FastAPI application, Pydantic schemas, controller & energy services
- `frontend/` — React + TypeScript + Vite + Tailwind CSS + Recharts + Lucide dashboard (8 pages)
- `notebooks/` — Executed Jupyter notebooks (`01_eda_occupancy_detection.ipynb`, `02_model_building_and_evaluation.ipynb`)
- `artifacts/` — Saved Joblib pipelines, JSON metrics, EDA analytics, and Matplotlib charts
- `tests/` — Pytest unit and API integration tests (14 tests)
- `docs/` — Agent Design Note, Privacy Policy Draft, Project Report, and 42 Viva Q&As

