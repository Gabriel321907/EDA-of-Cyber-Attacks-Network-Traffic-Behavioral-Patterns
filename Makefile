# FILE: Makefile
# CybersecurityEDA developer and CI entrypoints.
#
# Usage:
#   make help         — show all targets
#   make all          — run the full pipeline 01 → 09
#   make test         — run the pytest suite
#   make clean        — remove all generated artifacts (keeps data/raw/)
#   make format       — format the codebase with ruff
#   make lint         — lint the codebase with ruff and mypy
#   make up           — start the docker-compose stack
#   make down         — stop the docker-compose stack
#   make dashboard    — start the Streamlit dashboard locally
#   make api          — start the FastAPI service locally
#
# Every target works on both Windows (via Git Bash or WSL) and POSIX.

PYTHON ?= python
PIP ?= $(PYTHON) -m pip
PYTEST ?= $(PYTHON) -m pytest
UVICORN ?= $(PYTHON) -m uvicorn
STREAMLIT ?= $(PYTHON) -m streamlit
DOCKER_COMPOSE ?= docker compose

# Directories
DATA_RAW := data/raw
DATA_SAMPLES := data/samples
DATA_PROCESSED := data/processed
ARTIFACTS := artifacts
LOGS := $(ARTIFACTS)/logs
FIGURES := $(ARTIFACTS)/figures
REPORTS := $(ARTIFACTS)/reports
MODELS := $(ARTIFACTS)/models
FEATURES := $(ARTIFACTS)/features
EXPLAIN := $(ARTIFACTS)/explain
EXPORTS := $(ARTIFACTS)/exports

.PHONY: all help install test coverage lint format type-check clean \
        clean-samples clean-processed clean-artifacts clean-exports \
        ingest clean-data eda features train-nlp train-deep train-ann \
        evaluate export api dashboard up down logs

# --------------------------------------------------------------------------- #
# Meta
# --------------------------------------------------------------------------- #
help:
	@echo "CybersecurityEDA — available targets"
	@echo ""
	@echo "  make install          install pinned dependencies"
	@echo "  make test             run the pytest suite"
	@echo "  make coverage         run tests with coverage report"
	@echo "  make lint             ruff + mypy"
	@echo "  make format           ruff format"
	@echo ""
	@echo "  make all              run the full pipeline 01 → 09"
	@echo "  make ingest           pipelines/01_ingest.py"
	@echo "  make clean-data       pipelines/02_clean.py"
	@echo "  make eda              pipelines/03_eda.py"
	@echo "  make features         pipelines/04_features.py"
	@echo "  make train-nlp        pipelines/05_train_nlp.py"
	@echo "  make train-deep       pipelines/06_train_deep.py"
	@echo "  make train-ann        pipelines/07_train_ann.py"
	@echo "  make evaluate         pipelines/08_evaluate.py"
	@echo "  make export           pipelines/09_export_artifacts.py"
	@echo ""
	@echo "  make api              run FastAPI locally (port 8000)"
	@echo "  make dashboard        run Streamlit locally (port 8501)"
	@echo "  make up               docker compose up"
	@echo "  make down             docker compose down"
	@echo "  make logs             docker compose logs -f"
	@echo ""
	@echo "  make clean            remove generated artifacts (keeps data/raw/)"

# --------------------------------------------------------------------------- #
# Installation
# --------------------------------------------------------------------------- #
install:
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt
	$(PYTHON) -c "import pandas, sys; print('pandas', pandas.__version__, '|', sys.version.split()[0])"

# --------------------------------------------------------------------------- #
# Testing
# --------------------------------------------------------------------------- #
test:
	$(PYTEST) tests/ -v --tb=short

coverage:
	$(PYTEST) tests/ --cov=src --cov=api --cov=dashboard --cov=pipelines \
		--cov-report=term-missing --cov-report=html:artifacts/coverage

# --------------------------------------------------------------------------- #
# Lint / format
# --------------------------------------------------------------------------- #
lint:
	$(PYTHON) -m ruff check src api dashboard pipelines tests
	$(PYTHON) -m mypy src --ignore-missing-imports

format:
	$(PYTHON) -m ruff format src api dashboard pipelines tests
	$(PYTHON) -m ruff check --fix src api dashboard pipelines tests

type-check:
	$(PYTHON) -m mypy src --ignore-missing-imports

# --------------------------------------------------------------------------- #
# Pipeline stages (each depends on the one before)
# --------------------------------------------------------------------------- #
all: ingest clean-data eda features train-nlp train-deep train-ann evaluate export
	@echo ""
	@echo "✔ Pipeline complete"
	@echo "  Reports:  $(REPORTS)"
	@echo "  Models:   $(MODELS)"
	@echo "  Export:   $(EXPORTS)/latest"

ingest:
	$(PYTHON) pipelines/01_ingest.py

clean-data:
	$(PYTHON) pipelines/02_clean.py

eda:
	$(PYTHON) pipelines/03_eda.py

features:
	$(PYTHON) pipelines/04_features.py

train-nlp:
	$(PYTHON) pipelines/05_train_nlp.py

train-deep:
	-$(PYTHON) pipelines/06_train_deep.py

train-ann:
	$(PYTHON) pipelines/07_train_ann.py

evaluate:
	$(PYTHON) pipelines/08_evaluate.py

export:
	$(PYTHON) pipelines/09_export_artifacts.py

# --------------------------------------------------------------------------- #
# Local services
# --------------------------------------------------------------------------- #
api:
	$(UVICORN) api.main:app --host 127.0.0.1 --port 8000 --reload

dashboard:
	$(STREAMLIT) run dashboard/app.py --server.port=8501 --server.headless=true

# --------------------------------------------------------------------------- #
# Docker
# --------------------------------------------------------------------------- #
up:
	$(DOCKER_COMPOSE) -f docker/docker-compose.yml up --build

down:
	$(DOCKER_COMPOSE) -f docker/docker-compose.yml down

logs:
	$(DOCKER_COMPOSE) -f docker/docker-compose.yml logs -f

# --------------------------------------------------------------------------- #
# Cleanup
# --------------------------------------------------------------------------- #
clean: clean-samples clean-processed clean-artifacts
	@echo "✔ Cleaned generated data and artifacts (data/raw/ preserved)."

clean-samples:
	@echo "  cleaning $(DATA_SAMPLES)…"
	@rm -f $(DATA_SAMPLES)/*.parquet $(DATA_SAMPLES)/manifest.json

clean-processed:
	@echo "  cleaning $(DATA_PROCESSED)…"
	@rm -f $(DATA_PROCESSED)/*.parquet

clean-artifacts: clean-exports
	@echo "  cleaning $(ARTIFACTS) (excluding exports/)…"
	@rm -rf $(FIGURES)/* $(REPORTS)/* $(MODELS)/* $(FEATURES)/* $(EXPLAIN)/* $(LOGS)/*

clean-exports:
	@echo "  cleaning $(EXPORTS)…"
	@rm -rf $(EXPORTS)/*

# --------------------------------------------------------------------------- #
# Safety
# --------------------------------------------------------------------------- #
.PHONY: verify-raw
verify-raw:
	@echo "Verifying raw dataset…"
	@$(PYTHON) -c "import sys; from src.ingest.loader import list_raw_files; files = list_raw_files(); print(f'✔ {len(files)} raw files present'); [print(f'  {p.name}') for p in files]"