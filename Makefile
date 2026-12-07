# Carbon intensity forecasting for ISO New England
#
#   make - install dependencies and reproduce every figure and result
#   make test - run the test suite
#   make data - re-download raw data and rebuild hourly.csv (needs EIA_API_KEY in .env)
#   make clean - delete generated figures (keeps the data)
#   make clean-all - also delete the virtual environment and downloaded raw data

-include .env # EIA_API_KEY, only needed for `make data`
export

PYTHON ?= python3
VENV := .venv
PY := $(VENV)/bin/python
HOURLY := data/processed/hourly.csv

.PHONY: all install results test data clean clean-all

all: install results

# Virtual environment
$(VENV)/.installed: requirements.txt
	$(PYTHON) -m venv $(VENV)
	$(PY) -m pip install --upgrade pip
	$(PY) -m pip install -r requirements.txt
	touch $@

install: $(VENV)/.installed

# hourly.csv is committed to the repo so this should be skipped
# If it is missing it is rebuilt from the APIs but it requires EIA_API_KEY.
$(HOURLY):
	$(PY) src/fetch_eia.py
	$(PY) src/fetch_weather.py
	$(PY) src/build_dataset.py

results: install $(HOURLY)
	$(PY) src/explore.py
	$(PY) src/classify.py
	$(PY) src/regress.py

test: install
	$(PY) -m pytest tests/ -v

# Force a fresh download and rebuild even if hourly.csv exists
data: install
	rm -f $(HOURLY)
	$(MAKE) $(HOURLY)

clean:
	rm -rf figures __pycache__ src/__pycache__ tests/__pycache__ .pytest_cache

clean-all: clean
	rm -rf $(VENV) data/raw