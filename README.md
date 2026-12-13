# Brain MRI Segmentation of Lower-Grade Glioma

Segmenting the FLAIR abnormality in brain MRI of 110 lower-grade glioma patients with a U-Net,
then measuring the tumours and relating their shape to genomic subtypes. An end-to-end data
science project: exploratory analysis, controlled experiments, a test set evaluated once, a
statistical analysis of the model's measurements, and an in-browser demo.

**[Live demo](https://huggingface.co/spaces/truongdongto/brain-mri-lgg-segmentation)** ·
**[Technical report](docs/report.md)** · [Detailed results](docs/results.md) ·
[Usage](docs/usage.md) · [Model](https://huggingface.co/truongdongto/brain-mri-lgg-unet)

![The live demo segmenting a test patient in the browser](reports/figures/demo.gif)

*The [live demo](https://huggingface.co/spaces/truongdongto/brain-mri-lgg-segmentation) on the
hardest test patient, a small tumour. It runs in the browser in under a second with WebGPU, and
its 3D Dice (0.724) is identical to that of the Python pipeline.*

## Results

Mean per-patient 3D Dice on held-out patients, over three training seeds (mean ± std):

| Model | Validation (17 patients) | Test (17 patients) | Test 95% CI |
|---|---:|---:|---:|
| U-Net from scratch (baseline) | 0.738 ± 0.031 | 0.808 ± 0.025 | [0.764, 0.849] |
| U-Net with ImageNet ResNet34 encoder | 0.832 ± 0.021 | 0.855 ± 0.017 | [0.816, 0.892] |
| **+ tumour-weighted sampler + Focal Tversky loss (chosen)** | **0.851 ± 0.002** | **0.871 ± 0.001** | **[0.836, 0.903]** |

- **Every choice was made on validation, and the test set was evaluated once.**
- **Fewer missed tumours.** The chosen model misses half as many tumour slices as the pretrained
  encoder alone (5.3 against 11.3 of 206 per run). On the smallest tumours, its Dice rises from
  0.47 to 0.58.
- **Reliable volumes.** Tumour volumes measured from its masks agree with the manual masks with
  ICC 0.98.
- **Shape and genomic subtype.** Tumour compactness differs between genomic subtypes: 12 of 55
  planned tests remain significant after Benjamini–Hochberg correction.

![Three test patients never seen in training, with the manual outline in green and the model's in red](reports/figures/overview_examples.png)

*Three test patients never seen in training: a typical case, the easiest and the hardest. Green:
manual mask; red: model.*

## Highlights

- **No leakage by design.** The split is by patient, stratified by tumour volume and
  institution. Each scan is normalised with its own statistics. The test notebook refuses to run
  until the inference settings chosen on validation are committed.
- **Decisions backed by evidence, not one lucky run.** Every experiment ran with three seeds,
  under a decision rule fixed before the results. A change was kept only if its gain exceeded
  twice the seed-to-seed spread and held across patients (bootstrap CI).
- **Honest about the grey zones.**
  - Early stopping turned out to bias the first comparisons; this was detected and fixed.
  - The final model is a documented judgement call: its gain over the encoder alone did not pass
    the rule.
  - A post-processing step that raised Dice was rejected, because it deleted real tumour.
- **Beyond segmentation.** The model's measurements are checked with ICC and Bland–Altman.
  Their links to genomic subtypes are tested with effect sizes and false-discovery-rate
  control, the question of Buda et al. (2019).
- **Free in-browser demo.** The model is exported to ONNX and runs with ONNX Runtime Web. The
  JavaScript preprocessing reproduces the Python pipeline exactly: masks are identical on the
  example scans.
- **Engineered as a package.** The code is an installable `src/` package with validated configs,
  156 tests on synthetic data and pre-commit hooks. Training is reproducible on free Kaggle
  GPUs, about 10 GPU-hours in total.

## How it works

```mermaid
flowchart LR
    A["110 patients<br/>3,929 MRI slices"] --> B["EDA"]
    B --> C["Patient-level split<br/>76 / 17 / 17"]
    C --> D["Experiments on Kaggle<br/>3 seeds each"]
    D --> E["Validation<br/>model and pipeline choice"]
    E --> F["Test set<br/>evaluated once"]
    F --> G["Measurements<br/>volume, shape"]
    G --> H["Genomic subtypes<br/>55 tests, FDR"]
    F --> I["In-browser demo<br/>ONNX"]
```

| Step | What it does, and why | Analysis |
|---|---|---|
| Exploratory analysis | 65% of slices have no tumour and tumour is 1% of pixels, so Dice-based losses and per-patient metrics are used. Brightness differs 4.5× between scans, so each scan is normalised on its own. | [01](notebooks/01_eda.ipynb) |
| Data pipeline | Patient-level split stratified by volume × institution, per-scan z-scores, safe augmentations (horizontal flips, small affine). | [02](notebooks/02_data_pipeline_check.ipynb) |
| Baseline | U-Net from scratch (7.8M parameters, BCE + soft Dice). Its main error: it under-segments faint tissue and misses small tumours. | [03](notebooks/03_baseline_training.ipynb) |
| Experiments | Loss, sampling, pretrained encoder, 2.5D input and augmentation, one change at a time, then combinations. | [04](notebooks/04_experiments.ipynb) |
| Evaluation | TTA, threshold and post-processing chosen on validation (none passed the rule), then one test run with error analysis. | [05](notebooks/05_validation_tuning.ipynb), [06](notebooks/06_test_evaluation.ipynb) |
| Measurements | Model and manual masks compared (ICC, Bland–Altman), then shape and volume tested against genomic and clinical data. | [07](notebooks/07_volume_and_genomics.ipynb) |
| Demo | ONNX export and a static web page, checked against Python; a Gradio app for local use. | [space/](space/), [app/](app/) |

Each step and its numbers are in [docs/results.md](docs/results.md); the methods and their
reasoning are in the [technical report](docs/report.md).

## Reproduce

Requires [uv](https://docs.astral.sh/uv/), which installs Python 3.12 if needed.

| Step | Command | Where |
|---|---|---|
| Install | `make install` | local |
| Download the data (Kaggle API token) | `make data` | local |
| Run the tests (synthetic data, no download) | `make test` | local |
| Train every experiment × seed | [notebooks/kaggle_experiments.ipynb](notebooks/kaggle_experiments.ipynb) | Kaggle T4, about 10 GPU-hours in total |
| Analyse, tune, evaluate | notebooks 03–07 | local CPU |
| Build and serve the demo | `make demo-examples && make export-onnx && make demo-static` | local |

Run `make` to list every command. Configuration, GPU training, evaluation and publishing the
demo are described in [docs/usage.md](docs/usage.md).

## Project structure

```
├── configs/            default.yaml, debug/kaggle overrides, experiments/ (one change each)
├── data/               raw/ and processed/ are git-ignored; splits.csv is committed
├── docs/               technical report, detailed results, usage
├── notebooks/          01 EDA, 02 pipeline, 03 baseline, 04 experiments, 05-06 eval, 07 genomics
├── outputs/            git-ignored runs: phase4/, phase5/{round1,round2,final}/, evaluation/
├── reports/            figures and the test results table
├── scripts/            download data, demo examples, ONNX export, figures, deploy to Hugging Face
├── src/brainseg/
│   ├── data/           slice index, patient split, normalisation, augmentation, Dataset, data.csv
│   ├── models/         unet.py (from scratch); smp U-Net / U-Net++ with pretrained encoders
│   ├── losses.py       BCE + soft Dice (baseline), Dice, Focal Tversky
│   ├── metrics.py      per-patient 3D Dice, tumour-slice Dice, empty-slice false alarms
│   ├── engine.py       train/eval loops, AMP, early stopping, checkpoints
│   ├── train.py        CLI: train, resume, overfit check, data check
│   ├── postprocess.py  3D connected components per patient: none, largest, min size
│   ├── evaluate.py     CLI: predict runs on val/test (cached, optional TTA), score, ensemble
│   ├── features.py     tumour size and shape per patient (volume, solidity, circularity, ...)
│   ├── stats.py        ICC, Bland-Altman, association tests with effect sizes, FDR
│   ├── inference.py    segment any scan with the training preprocessing (used by the demo)
│   ├── config.py       config loading with inheritance and CLI overrides
│   ├── utils.py        seeding, device selection, run directories
│   └── viz.py          MRI + mask plotting helpers
├── app/                Gradio demo (app.py) and the model card
├── space/              static demo for Hugging Face: page, JS pipeline, ONNX export target
└── tests/
```

## Limitations

- **Small data.** 110 patients from one public dataset; validation and test have 17 patients
  each, so a single patient moves the mean by several points. There is no external cohort.
- **2D model.** The model sees one slice at a time and has no 3D context; the 2.5D input tested
  in Phase 5 did not pass the decision rule.
- **Sizes in voxels.** The images carry no pixel spacing or slice thickness, so volumes are
  voxel counts, not millilitres.
- **Unnamed subtypes.** The genomic cluster codes are not documented in the dataset, so the shape
  associations cannot be interpreted clinically here. They are associations, not causes or
  predictions.
- **A judgement call.** The final model's gain over the pretrained encoder alone (+0.019) was
  consistent across patients but smaller than the rule required; both are reported on test.
- **Not a medical device.** This is an educational and research project, not intended for
  clinical use.

## Roadmap

- [x] Phase 1: repository setup (structure, config system, reproducibility, tests, linting)
- [x] Phase 2: exploratory data analysis
- [x] Phase 3: data pipeline (patient-level split, augmentation)
- [x] Phase 4: baseline U-Net implemented from scratch
- [x] Phase 5: experiments (loss, sampling, pretrained encoder, 2.5D input, combinations)
- [x] Phase 6: evaluation and error analysis
- [x] Phase 7: tumour volume and shape features vs. genomic subtypes
- [x] Phase 8: in-browser demo on Hugging Face Spaces (ONNX Runtime Web)
- [x] Phase 9: write-up (README, technical report)

## License

The code is released under the [MIT License](LICENSE). The license does not cover the data: the
LGG MRI Segmentation images and masks, and the model weights trained on them, are subject to the
dataset's terms of use (Kaggle and The Cancer Imaging Archive). Please cite Buda et al. (2019),
below, when using them.

## Data and citation

[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation): brain
MRI of 110 patients from The Cancer Genome Atlas (TCGA) lower-grade glioma collection, obtained
from The Cancer Imaging Archive (TCIA). The dataset has 3,929 axial slices, 256 × 256, with three
channels (pre-contrast, FLAIR, post-contrast) and manual masks of the FLAIR abnormality.
`data.csv` holds clinical data and genomic clusters per patient.

Buda M., Saha A., Mazurowski M. A. *Association of genomic subtypes of lower-grade gliomas with
shape features automatically extracted by a deep learning algorithm.* Computers in Biology and
Medicine, 2019, 109: 218–225. https://doi.org/10.1016/j.compbiomed.2019.05.002
