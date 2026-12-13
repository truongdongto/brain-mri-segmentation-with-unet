.DEFAULT_GOAL := help
.PHONY: help install demo demo-examples demo-static export-onnx deploy-dry-run data lint format test check-config check-data overfit train resume notebook

CONFIG ?= configs/default.yaml
STEPS ?= 200

help:  ## Show available commands
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  \033[36m%-13s\033[0m %s\n", $$1, $$2}'

install:  ## Create .venv, install the package with dev tools, experiment and demo extras, hooks
	uv sync --extra dev --extra experiments --extra app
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

CHECKPOINT ?= $(firstword $(wildcard outputs/phase5/final/*_final-r34-sampler-ft-s42/best.pt))

demo-examples:  ## Save three test patients as demo examples (app/examples, space/examples)
	uv run python scripts/make_demo_examples.py

demo:  ## Run the Gradio demo locally (CHECKPOINT=path/to/best.pt)
	BRAINSEG_CHECKPOINT=$(CHECKPOINT) uv run python app/app.py

export-onnx:  ## Export the demo model to space/model.onnx and check it against PyTorch
	uv run python scripts/export_onnx.py --checkpoint $(CHECKPOINT)

demo-static:  ## Serve the static (in-browser) demo at http://localhost:8000
	cd space && uv run python -m http.server 8000

deploy-dry-run:  ## Show what scripts/deploy_space.py would upload
	uv run python scripts/deploy_space.py --checkpoint $(CHECKPOINT) --dry-run
