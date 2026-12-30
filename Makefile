.PHONY: setup bootstrap ingest transform train export-pbi export-pages dashboard test lint typecheck all

PYTHON ?= python3

setup:
	$(PYTHON) -m pip install -e ".[dev]"

bootstrap:
	$(PYTHON) -m hk_ae_surge.cli bootstrap --days 60

ingest:
	$(PYTHON) -m hk_ae_surge.cli ingest --source all

transform:
	$(PYTHON) -m hk_ae_surge.cli transform

train:
	$(PYTHON) -m hk_ae_surge.cli train

export-pbi:
	$(PYTHON) -m hk_ae_surge.cli export-pbi

export-pages:
	$(PYTHON) -m hk_ae_surge.cli export-pages

dashboard:
	streamlit run app/streamlit_app.py

test:
	pytest -v

lint:
	ruff check src tests app

typecheck:
	mypy src

all: bootstrap transform train export-pbi export-pages
