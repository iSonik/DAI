VENV := .venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

.DEFAULT_GOAL := help

.PHONY: help setup dev test sleep clean lint format

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

setup: $(VENV) ## Install package and run setup
	$(PIP) install .
	$(PYTHON) -m dai.setup_dai

dev: $(VENV) ## Install in editable mode with dev deps
	$(PIP) install -e ".[dev]" 2>/dev/null || $(PIP) install -e .
	$(PIP) install pytest ruff

test: ## Run tests
	$(PYTHON) -m pytest tests/ -v

lint: ## Lint with ruff
	$(PYTHON) -m ruff check .

format: ## Format with ruff
	$(PYTHON) -m ruff format .
	$(PYTHON) -m ruff check --fix .

sleep: ## Run the sleep/dream runner
	$(PYTHON) -m dai.sleep.runner

clean: ## Remove build artifacts and caches
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache .ruff_cache
	rm -rf *.egg-info dist build

$(VENV):
	python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
