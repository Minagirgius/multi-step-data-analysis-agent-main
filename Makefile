VENV?=.venv
PY?=python

install:
	$(PY) -m venv $(VENV)
	$(VENV)/bin/pip install -r requirements.txt

index:
	$(VENV)/bin/$(PY) -m src.main index

run:
	$(VENV)/bin/$(PY) -m src.main run --csv data/csv/sample_sales.csv --query "Analyze this dataset and give top insights and cleaning recommendations"

eval:
	$(VENV)/bin/$(PY) -m src.eval.run_eval --cases eval/test_cases.json

ui:
	$(VENV)/bin/streamlit run src/app.py
