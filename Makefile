.PHONY: setup data train evaluate app test lint all

PYTHON ?= python3
VENV ?= .venv
BIN := $(VENV)/bin

setup:
	$(PYTHON) -m venv $(VENV)
	$(BIN)/pip install --upgrade pip
	$(BIN)/pip install -e ".[dev]"

data:
	$(BIN)/python -m ipl_wp download
	$(BIN)/python -m ipl_wp parse

train:
	$(BIN)/python -m ipl_wp train

evaluate:
	$(BIN)/python -m ipl_wp evaluate

app:
	$(BIN)/streamlit run app/Match_Explorer.py

test:
	$(BIN)/pytest -q

lint:
	$(BIN)/ruff check src tests app

all: data train evaluate
