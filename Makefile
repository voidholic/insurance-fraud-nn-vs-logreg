# On Windows without make, run the commands shown under each target.
PYTHON ?= python

.PHONY: install data train evaluate all notebook test lint app

install:
	$(PYTHON) -m pip install -r requirements-dev.txt
	$(PYTHON) -m pip install --no-deps -e .

data:
	$(PYTHON) -m fraud_triage data

train:
	$(PYTHON) -m fraud_triage train

evaluate:
	$(PYTHON) -m fraud_triage evaluate

# Download the data and regenerate every model, metric and figure.
all:
	$(PYTHON) -m fraud_triage all

notebook:
	$(PYTHON) -m nbconvert --to notebook --execute --inplace \
		--ExecutePreprocessor.record_timing=False notebooks/01_model_comparison.ipynb

app:
	$(PYTHON) -m streamlit run app/streamlit_app.py

test:
	$(PYTHON) -m pytest

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .
