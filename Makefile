.PHONY: setup train notebooks test run

setup:
	python3 -m venv .venv
	.venv/bin/pip install --upgrade pip
	.venv/bin/pip install -r requirements.txt

train:
	.venv/bin/python -m ml.eda
	.venv/bin/python -m ml.train_and_evaluate

notebooks:
	.venv/bin/python -m ml.generate_notebooks

test:
	.venv/bin/pytest -v

run:
	.venv/bin/streamlit run streamlit_app.py
