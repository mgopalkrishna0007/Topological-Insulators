PY ?= python3

.PHONY: all fast test validate overview clean

all:
	$(PY) scripts/run_all.py

fast:
	$(PY) scripts/run_all.py --fast

test:
	$(PY) -m pytest -q tests

validate:
	$(PY) scripts/validate.py

overview:
	$(PY) scripts/overview_figure.py

clean:
	rm -rf .pytest_cache __pycache__ */__pycache__
