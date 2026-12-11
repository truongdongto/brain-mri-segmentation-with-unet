.DEFAULT_GOAL := help
.PHONY: help install data lint format test check-config check-data overfit train resume notebook

CONFIG ?= configs/default.yaml
STEPS ?= 200

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv, install the package with dev tools and Phase 5 extras, git hooks
	uv sync --extra dev --extra experiments
	uv run pre-commit install

data:  ## Download the dataset from Kaggle into data/raw (needs a Kaggle API token)
	bash scripts/download_data.sh

lint:  ## Check code style (code and notebooks)
	uv run ruff check src tests notebooks
	uv run ruff format --check src tests notebooks

format:  ## Auto-fix code style (code and notebooks)
	uv run ruff check --fix src tests notebooks
	uv run ruff format src tests notebooks

test:  ## Run unit tests
	uv run pytest

check-config:  ## Print the resolved config without training (CONFIG=...)
	uv run python -m brainseg.train --config $(CONFIG) --dry-run

check-data:  ## Build split, datasets and loaders; print a summary and one batch (CONFIG=...)
	uv run python -m brainseg.train --config $(CONFIG) --check-data

overfit:  ## Sanity check: overfit one batch of tumour slices (CONFIG=..., STEPS=200)
	uv run python -m brainseg.train --config $(CONFIG) --overfit-batch $(STEPS)

train:  ## Train with a config (CONFIG=configs/debug.yaml)
	uv run python -m brainseg.train --config $(CONFIG)

resume:  ## Continue an interrupted run (RUN=outputs/<run>)
	uv run python -m brainseg.train --resume $(RUN)

notebook:  ## Start JupyterLab using the project environment
	uv run jupyter lab
