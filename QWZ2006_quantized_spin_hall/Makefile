PY ?= python3

.PHONY: all fast test tables validate overview clean

all:
	$(PY) scripts/run_all.py

fast:
	QWZ_FAST=1 $(PY) scripts/run_all.py

test:
	$(PY) -m pytest -q tests

validate:
	$(PY) scripts/validate.py

overview:
	$(PY) scripts/overview_figure.py

tables:
	$(PY) scripts/make_report_tables.py

clean:
	rm -rf results/figures/* results/data/* results/tables/* results/validation_report.md .pytest_cache __pycache__ */__pycache__
