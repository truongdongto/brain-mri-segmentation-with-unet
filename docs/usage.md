# Usage

How to install the project, train on a GPU, run the experiments, evaluate, and build or publish
the demo. Back to the [README](../README.md).

## Install and check

Requires [uv](https://docs.astral.sh/uv/); it installs Python 3.12 if needed.

```bash
make install        # create .venv, install package + dev tools, git hooks
make data           # download the dataset (needs a Kaggle API token)
make test           # run unit tests
make check-config CONFIG=configs/debug.yaml
make check-data     # build split, datasets and loaders; print the split and one batch
```

Run `make` to list all commands. Notebooks import the package directly
(`from brainseg.utils import seed_everything`) after `make install`.

### Configuration

Every run reads a YAML config. Experiment configs inherit `configs/default.yaml` with
`base: default.yaml` and list only what changes. Any value can be overridden on the
command line; unknown keys raise an error, so typos fail fast:

```bash
uv run python -m brainseg.train --config configs/debug.yaml train.lr=3e-4 train.epochs=5
```

Each run writes its resolved config to `outputs/<timestamp>_<experiment_name>/`.

### Training on a GPU (Kaggle / Colab)

Import [notebooks/kaggle_train.ipynb](../notebooks/kaggle_train.ipynb) into Kaggle, attach the
dataset and a GPU, and run it: it clones the repository, checks the data, runs the overfit
sanity check, trains, and zips the run for download. The same commands work anywhere:

```bash
python -m brainseg.train --config configs/kaggle.yaml --check-data       # data pipeline
python -m brainseg.train --config configs/kaggle.yaml --overfit-batch 200  # Dice should near 1
python -m brainseg.train --config configs/kaggle.yaml                    # train
python -m brainseg.train --resume outputs/<run>                          # continue a run
```

Each run folder holds `config.yaml`, `history.csv`, `best.pt` (best validation 3D Dice),
`last.pt` (for resuming), `summary.json`, and the best epoch's validation results per patient
and per slice (`val_patients.csv`, `val_slices.csv`) for error analysis. On Colab, point to wherever the data was
unzipped: `paths.data_dir=/content/data/kaggle_3m`.

**Experiments (Phase 5).** Each file in [configs/experiments/](../configs/experiments/) changes one
thing in the baseline (rounds 1 and 2), or combines the changes that passed (`final-*`). [notebooks/kaggle_experiments.ipynb](../notebooks/kaggle_experiments.ipynb)
trains every experiment × seed in one Kaggle session. It skips finished runs, stops before the
12-hour limit, and zips the results. A single run works the same way from the command line:

```bash
python -m brainseg.train --config configs/experiments/focal-tversky.yaml seed=43
```

### Evaluation (Phase 6)

`brainseg.evaluate` predicts each run's `best.pt` on a split, then scores it with the same
metrics as during training. Predictions are cached in the run folder (`probs_<split>.npz`), so
changing the threshold or the post-processing needs no new prediction. Post-processing works on
3D connected components per patient: `none`, `largest_component`, or `min_size` (smallest
component kept, in voxels). Settings come from the `evaluate` section of the config; flags
override them.

```bash
# Three seeds of one configuration on validation, with TTA, post-processing and their ensemble
python -m brainseg.evaluate outputs/phase5/final/*_final-r34-sampler-ft-s* --split val \
    --tta --postprocess min_size --min-size 250 --ensemble
```

Each call writes `metrics.csv` (one row per run, the ensemble, mean and std over runs),
per-patient and per-slice tables and `settings.json` to `outputs/evaluation/<timestamp>_<split>/`.
The test split is evaluated once, after every choice has been made on validation:
[notebooks/05_validation_tuning.ipynb](../notebooks/05_validation_tuning.ipynb) chooses TTA, the
threshold and the post-processing with a rule fixed in advance and writes
`configs/evaluation.yaml`. [notebooks/06_test_evaluation.ipynb](../notebooks/06_test_evaluation.ipynb)
then evaluates the test set; it refuses to run until that file and notebook 05 are committed.

The README's overview figure is drawn from the cached test predictions, without predicting again:
`uv run python scripts/make_overview_figure.py`.

### Demo (Phase 8)

Two versions of the same demo: segment a scan slice by slice, show the outline on each slice,
and measure the tumour. With a manual mask they also report the 3D Dice. Three test patients
serve as examples: a typical case, the best one and the hardest one.

- **In the browser ([space/](../space/)), published as a free static Hugging Face Space.** The
  model is exported to ONNX ([scripts/export_onnx.py](../scripts/export_onnx.py)) and runs with
  ONNX Runtime Web, so no image leaves the visitor's computer. The preprocessing is ported to
  JavaScript ([space/pipeline.js](../space/pipeline.js)) and checked against Python with Node
  ([space/dev/check_pipeline.mjs](../space/dev/check_pipeline.mjs)). On the three examples, the
  model input, the masks and the Dice are identical.
- **In Python ([app/app.py](../app/app.py)), a Gradio app for local use.** It goes through
  [src/brainseg/inference.py](../src/brainseg/inference.py) and reproduces the test-set Dice
  exactly. Hosting a Gradio Space requires a Hugging Face PRO subscription.

```bash
make demo-examples   # save the three test patients (app/examples, space/examples; git-ignored)
make export-onnx     # space/model.onnx and model.json, checked against PyTorch
make demo-static     # in-browser demo at http://localhost:8000
make demo            # Gradio app
```

To publish, log in with a write token (`hf auth login`), then:

```bash
make deploy-dry-run  # list what would be uploaded
uv run python scripts/deploy_space.py --checkpoint <best.pt> [--public] [--no-examples]
```

The script uploads the checkpoint and its ONNX export to a model repo with a
[model card](../app/MODEL_CARD.md), and `space/` to a static Space (`--kind gradio` publishes the
Gradio app instead). Both repos are private unless `--public` is given. The examples are dataset
slices, so check the dataset's terms of use before publishing them.

### Developing on an Intel Mac

PyTorch's last Intel-Mac release is 2.2.2, which needs NumPy 1.x. `pyproject.toml` pins
both only on Intel Macs, so local development works on CPU while real training runs on a
Kaggle or Colab GPU.
