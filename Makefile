.PHONY: setup train notebooks test backend frontend build

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r backend/requirements.txt
	cd frontend && npm install

train:
	.venv/bin/python -m ml.eda
	.venv/bin/python -m ml.train_and_evaluate

notebooks:
	.venv/bin/python -m ml.generate_notebooks

test:
	.venv/bin/pytest -v

backend:
	.venv/bin/uvicorn backend.app.main:app --reload --port 8000

frontend:
	cd frontend && npm run dev

build:
	cd frontend && npm run build

