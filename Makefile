PYTHON ?= .venv/bin/python

.PHONY: setup data reproduce test
setup:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
data:
	$(PYTHON) scripts/download_data.py
reproduce: data
	$(PYTHON) main.py
	$(PYTHON) -m pytest -q
test:
	$(PYTHON) -m pytest -q
