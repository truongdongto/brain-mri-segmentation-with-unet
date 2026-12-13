# Brain MRI Segmentation (LGG) with U-Net

Segmenting FLAIR abnormalities in brain MRI of lower-grade glioma (LGG) patients with a
U-Net, evaluated on **patient-level splits** so that no patient appears in both training
and test data.

**Result on 17 held-out test patients:** mean per-patient 3D Dice **0.871** (95% CI
0.836–0.903) with an ImageNet-pretrained ResNet34 U-Net, against 0.808 for a U-Net trained from
scratch. Every choice was made on validation first; the test set was evaluated once
([results](#results)). From the masks, tumour volume is measured with ICC 0.98, and tumour
compactness differs between genomic subtypes after correction for multiple testing
([Phase 7](#from-masks-to-measurements-phase-7)).

> Work in progress. See the [roadmap](#roadmap).

## Dataset

[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
(Buda et al., 2019): brain MRI of 110 patients from The Cancer Genome Atlas (TCGA)
lower-grade glioma collection, obtained from The Cancer Imaging Archive (TCIA).

- About 3.9k axial slices, 256×256, 3 channels (pre-contrast, FLAIR, post-contrast)
- Manual binary masks of FLAIR abnormality
- `data.csv`: clinical data and tumour genomic clusters per patient

## Project structure

```
├── configs/            default.yaml, debug/kaggle overrides, experiments/ (one change each)
├── data/               raw/ and processed/ are git-ignored; splits.csv is committed
├── notebooks/          01 EDA, 02 pipeline, 03 baseline, 04 experiments, 05-06 eval, 07 genomics
├── outputs/            git-ignored runs: phase4/, phase5/{round1,round2,final}/, evaluation/
├── reports/figures/    figures used in the README and write-up
├── scripts/            download_data.sh, make_demo_examples.py, deploy_space.py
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
├── app/                Gradio demo: app.py, Space card and requirements, model card
└── tests/
```

## Quickstart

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

Import [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb) into Kaggle, attach the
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

**Experiments (Phase 5).** Each file in [configs/experiments/](configs/experiments/) changes one
thing in the baseline (rounds 1 and 2), or combines the changes that passed (`final-*`). [notebooks/kaggle_experiments.ipynb](notebooks/kaggle_experiments.ipynb)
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
[notebooks/05_validation_tuning.ipynb](notebooks/05_validation_tuning.ipynb) chooses TTA, the
threshold and the post-processing with a rule fixed in advance and writes
`configs/evaluation.yaml`. [notebooks/06_test_evaluation.ipynb](notebooks/06_test_evaluation.ipynb)
then evaluates the test set; it refuses to run until that file and notebook 05 are committed.

### Demo (Phase 8)

A Gradio app ([app/app.py](app/app.py)) segments a scan slice by slice, shows the outline on
each slice, and measures the tumour (volume, compactness). With a manual mask it also reports
the 3D Dice. Three test patients serve as examples: a typical case, the best one and the
hardest one. On those examples the app reproduces the test-set Dice exactly, because it applies
the training preprocessing through [src/brainseg/inference.py](src/brainseg/inference.py).

```bash
make demo-examples   # save the three test patients to app/examples (git-ignored)
make demo            # run locally with the main model's seed-42 checkpoint
```

To publish it on Hugging Face Spaces, log in with a write token (`hf auth login`) and push this
repository first: the Space installs `brainseg` from GitHub. Then:

```bash
make deploy-dry-run  # list what would be uploaded
uv run python scripts/deploy_space.py --checkpoint <best.pt> [--public] [--no-examples]
```

The script uploads the checkpoint to a model repo with a [model card](app/MODEL_CARD.md), and
`app/` to a Gradio Space that downloads the model from there. Both repos are private unless
`--public` is given. The examples are dataset slices, so check the dataset's terms of use
before publishing them.

### Developing on an Intel Mac

PyTorch's last Intel-Mac release is 2.2.2, which needs NumPy 1.x. `pyproject.toml` pins
both only on Intel Macs, so local development works on CPU while real training runs on a
Kaggle or Colab GPU.

## Data insights (EDA)

Full analysis: [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

- **Strong class imbalance:** 65% of slices contain no tumour, and tumour is 1% of all pixels.
- **Tumour size varies 45× between patients.** On 23% of tumour slices the tumour covers less
than 1% of the image, mostly at the top or bottom edge of a lesion.
- **FLAIR carries the signal:** on its own it separates tumour from other head pixels with
AUC 0.82, while pre- and post-contrast are at chance. 10 scans lack one or both of them.
- **Intensities are not standardised:** FLAIR brightness differs 4.5× between scans, so images
are normalised per scan.
- **Tumours are evenly split between hemispheres** in centred heads, so horizontal flips are a
safe augmentation and vertical flips are not.

![FLAIR separates tumour from other head pixels; pre- and post-contrast do not](reports/figures/eda_tumour_vs_head_intensity.png)

![Where tumours appear: frequency per pixel over all tumour slices](reports/figures/eda_tumour_heatmap.png)

## Data pipeline

Patient-level split (seed 42), stratified by tumour-volume tertile × institution, saved in
[data/splits.csv](data/splits.csv) and reused by every run:

| Split | Patients | Slices | Tumour slices | Median tumour volume (px) |
|---|---:|---:|---:|---:|
| train | 76 | 2,729 | 35.8% | 19.0k |
| val | 17 | 594 | 32.2% | 18.9k |
| test | 17 | 606 | 34.0% | 17.2k |

- Every large institution (DU, HT, CS, FG) is in every split; stratifying on tumour volume
alone left FG out of the validation set.
- Each scan is z-scored with its own statistics inside the head region, so nothing leaks
between splits; this removes the 4.5× brightness differences between scans.
- Training augmentation: horizontal flip, small rotation/shift/scale, brightness, contrast and
gamma. No vertical flip.
- Checks: `make check-data` and
[notebooks/02_data_pipeline_check.ipynb](notebooks/02_data_pipeline_check.ipynb).

![Augmented training slices: masks stay on the lesion](reports/figures/pipeline_augmentations.png)

## Roadmap

- [x] Phase 1: repository setup (structure, config system, reproducibility, tests, linting)
- [x] Phase 2: exploratory data analysis
- [x] Phase 3: data pipeline (patient-level split, augmentation)
- [x] Phase 4: baseline U-Net implemented from scratch
- [x] Phase 5: experiments (loss, sampling, pretrained encoder, 2.5D input, combinations)
- [x] Phase 6: evaluation and error analysis
- [x] Phase 7: tumour volume and shape features vs. genomic subtypes
- [ ] Phase 8: Gradio demo on Hugging Face Spaces
- [ ] Phase 9: write-up

## Results

Mean per-patient 3D Dice over three seeds (mean ± std). Every choice was made on the 17
validation patients (594 slices); the 17 test patients (606 slices) were evaluated once, at the
end of Phase 6.

| Model | Validation | Test | Test 95% CI |
|---|---:|---:|---:|
| Baseline: U-Net from scratch, BCE + soft Dice | 0.738 ± 0.031 | 0.808 ± 0.025 | [0.764, 0.849] |
| U-Net with ImageNet ResNet34 encoder | 0.832 ± 0.021 | 0.855 ± 0.017 | [0.816, 0.892] |
| **+ tumour-weighted sampler + Focal Tversky (chosen)** | **0.851 ± 0.002** | **0.871 ± 0.001** | [0.836, 0.903] |

The sections below follow the project in order: baseline, experiments, inference pipeline,
test, and measurements derived from the masks.

### Baseline (Phase 4)

| Model | Params | 3D Dice | 3D IoU | Dice, tumour slices | False alarms, empty slices | Time / epoch |
|---|---:|---:|---:|---:|---:|---:|
| U-Net from scratch, BCE + soft Dice (baseline) | 7.8M | **0.760** | 0.644 | 0.700 | 5.5% | 31 s |

- **3D Dice** is computed per patient over the whole scan, then averaged over patients.
  False alarms are the share of tumour-free slices with any predicted tumour pixel.
  Time is the median epoch time on a Kaggle GPU.
- **Baseline setup:** AdamW (lr 1e-3, halved when validation 3D Dice stalls), batch size 16,
  50 epochs. The best epoch was 45. Buda et al. (2019) report a mean Dice of 82% with their own
  split and evaluation, so that comparison is only indicative.
- **Most patients are segmented well:** median 3D Dice is 0.84, and 10 of 17 patients reach 0.8.
  The mean is pulled down by three patients at 0.28–0.50.
- **The main error is under-segmentation:** pixel precision is 0.86 but recall only 0.75. On the
  worst patients the model marks the bright core of the lesion and misses its fainter parts.
- **Small tumours are hard, as the EDA predicted:** mean Dice is 0.40 when the tumour covers
  less than 0.5% of the image and 0.80 above 3%. 19 of 191 tumour slices get no prediction.
- **False alarms are mostly small** (median 89 px), which points to removing small connected
  components in post-processing (Phase 6).

Full analysis: [notebooks/03_baseline_training.ipynb](notebooks/03_baseline_training.ipynb).

![Baseline learning curves: loss, validation Dice and false alarms per epoch](reports/figures/baseline_learning_curves.png)

![Worst and best validation patients; green: ground truth, red: prediction](reports/figures/baseline_best_worst.png)

### Experiments (Phase 5)

Each experiment changes one thing in the baseline and runs with three seeds (42, 43, 44), in two
rounds. The decision rule was fixed before the runs: keep a change only if its mean gain exceeds
twice the baseline's standard deviation over seeds **and** the bootstrap 95% CI of the
per-patient gain excludes 0.

| Round | Experiment | 3D Dice (mean ± std) | Gain [95% CI] | Recall | Missed tumour slices | False alarms |
|---|---|---:|---:|---:|---:|---:|
| 1 | Baseline | 0.738 ± 0.031 | | 0.77 | 15.0 | 13.8% |
| 1 | Focal Tversky loss (α = 0.7) | 0.797 ± 0.033 | +0.059 [0.020, 0.104] | 0.87 | 12.3 | 11.0% |
| 1 | **Tumour-weighted sampler** | **0.822 ± 0.013** | **+0.084 [0.042, 0.133]** | 0.84 | 9.3 | 9.8% |
| 1 | No augmentation | 0.771 ± 0.024 | +0.033 [0.014, 0.054] | 0.76 | 15.3 | 8.0% |
| 2 | **Pretrained ResNet34 encoder** | **0.836 ± 0.008** | **+0.098 [0.053, 0.153]** | 0.84 | 14.3 | 3.5% |
| 2 | 2.5D input (FLAIR of slices z−1, z, z+1) | 0.784 ± 0.015 | +0.046 [−0.002, 0.104] | 0.83 | 11.3 | 8.4% |

Missed tumour slices: out of 191 per run, with no predicted pixel. False alarms: share of the 403
empty slices with any predicted pixel. Recall and both counts are means over the seeds.

- **Two changes pass the rule, and they fix different errors.** The ImageNet-pretrained encoder
  is the most precise (precision 0.91, false alarms cut to a quarter) and the most stable over
  seeds, yet it misses as many tumour slices as the baseline. The tumour-weighted sampler misses
  38% fewer tumour slices, and Dice on small tumours (< 1% of the image) rises from 0.47 to 0.58.
  The final round combines the two.
- **Focal Tversky fixes the under-segmentation**, as intended: recall rises from 0.77 to 0.87 at
  unchanged precision. Its gain is just short of the threshold, so it is tested again on top of
  the combination.
- **The 2.5D input does not pass:** it misses fewer slices, but only 11 of 17 patients improve.
  Switching augmentation off did not hurt, but does not pass the rule either; it stays on.
- **Lesson on the protocol:** with a patience of 10 epochs, early stopping cut all baseline runs
  short (21–41 epochs) on noisy validation scores. Comparing all runs over their first 21 epochs
  confirms the encoder's and the sampler's gains. The final round trains every run for the full
  50 epochs. The Phase 4 single run (0.760) lies inside the baseline's spread over seeds.

![Validation 3D Dice per seed for each experiment](reports/figures/experiments_seeds.png)

### Final round: combinations (Phase 5)

The two changes that passed, combined with the pretrained encoder, plus Focal Tversky on top.
Every run trains for all 50 epochs (early stopping off), three seeds each. The reference is the
encoder alone, and the decision rule is the same.

| Configuration | 3D Dice (mean ± std) | Gain [95% CI] | Recall | Precision | Missed tumour slices | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained encoder alone (reference) | 0.832 ± 0.021 | | 0.85 | 0.88 | 14.3 | 4.5% |
| + tumour-weighted sampler | 0.848 ± 0.004 | +0.016 [0.002, 0.029] | 0.83 | 0.91 | 11.0 | 4.2% |
| **+ sampler + Focal Tversky** | **0.851 ± 0.002** | **+0.019 [0.009, 0.031]** | 0.88 | 0.87 | 8.7 | 5.8% |

- **Both combinations beat the encoder alone for most patients** (14 and 15 of 17; both CIs
  exclude 0) and are far more stable over seeds: the worst seed is 0.844 or 0.850, against 0.811.
- **Neither passes the first part of the rule:** the gains are 0.8–0.9 times the reference's
  spread over seeds, not 2. The evidence is weaker than for the changes kept earlier.
- **Chosen for Phase 6: + sampler + Focal Tversky.** This is a judgement, not a pass of the rule.
  All three candidates share the same architecture and inference cost. This one is the most
  stable, misses the fewest tumour slices, and has the best Dice on small tumours (0.63 against
  0.54). Its cost is a few more false alarms. The test set reports all three seeds, with the
  encoder alone next to it (see below).
- **Training for all 50 epochs did not help the encoder alone** (0.832, against 0.836 with early
  stopping), so early stopping had not been holding it back.

Full analysis: [notebooks/04_experiments.ipynb](notebooks/04_experiments.ipynb).

![Final round: 3D Dice per seed and mean validation curves](reports/figures/experiments_final.png)

### Inference pipeline (Phase 6, validation)

Test-time augmentation (horizontal flip), the threshold (0.30–0.70) and post-processing (keep
the largest 3D component, or remove components below 50–500 voxels) were tested step by step on
validation. The rule was fixed in advance: a change must raise the mean 3D Dice by at least
0.005, for every seed, without missing more tumour slices. **No step passed**, so the model is
used as trained: no TTA, threshold 0.5, no post-processing.

- **TTA and the threshold barely matter.** TTA changed the mean 3D Dice by −0.0007 and the
  threshold by at most 0.0004, because the probabilities are close to 0 or 1.
- **Post-processing traded false alarms against missed tumour.** Keeping only the largest 3D
  component raised the 3D Dice by 0.010 and removed 83% of the false alarms, but it deleted real
  tumour on 2.7 slices per run, so the rule rejected it. Removing components below 250 voxels
  cut false alarms by 60% at no cost, but gained only 0.003.

Full analysis: [notebooks/05_validation_tuning.ipynb](notebooks/05_validation_tuning.ipynb).

### Test set (Phase 6)

Evaluated once, at commit `82c68e8`, after the pipeline above had been committed.

| Model | 3D Dice | 3D IoU | Dice, tumour slices | Missed tumour slices | False alarms |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.808 ± 0.025 | 0.689 | 0.733 | 8.7 | 9.9% |
| Pretrained encoder alone | 0.855 ± 0.017 | 0.756 | 0.772 | 11.3 | 2.8% |
| **Chosen model** | **0.871 ± 0.001** | **0.778** | **0.808** | **5.3** | 4.5% |

Missed tumour slices: out of 206 per run, with no predicted pixel. False alarms: share of the 400
empty test slices with any predicted pixel. All values are means over three seeds.

- **The validation ranking holds on unseen patients.** The chosen model is again the most stable
  over seeds, and it beats the encoder alone by 0.016 on test (0.019 on validation).
- **Every model scores higher on test than on validation** (+0.02 to +0.07). The test split
  happens to contain no very hard case: the worst patient scores 0.73, against 0.63 on
  validation. With 17 patients per split, the fair summary is a 3D Dice of about 0.85–0.87.
- **The Phase 5 trade-off reproduces.** The chosen model misses half as many tumour slices as
  the encoder alone (5.3 against 11.3). On the smallest tumours (< 0.5% of the image) it reaches
  Dice 0.58, against 0.47 for the encoder alone and 0.39 for the baseline. In exchange it raises
  more false alarms than the encoder alone (18 against 11 empty slices per run).
- **No lesion is missed:** every test patient scores between 0.73 and 0.96. The three worst are
  the two smallest tumours and the largest, most diffuse one. The remaining errors lie at
  uncertain boundaries: faint margins, darker pockets and lesion edges.
- **The only scan from institution EZ is a test patient**, so that site was never seen in
  training. It scores 0.91; with one patient, this is only a hint of generalisation to a new site.
- **Comparison:** Buda et al. (2019) report a mean Dice of 82% with their own split and
  evaluation; this model reaches 87.1% on test. The comparison is only indicative.

Full analysis: [notebooks/06_test_evaluation.ipynb](notebooks/06_test_evaluation.ipynb).

![Per-patient 3D Dice on validation and test, for each model](reports/figures/evaluation_test_per_patient.png)

![The five worst test patients; green: ground truth, red: prediction](reports/figures/evaluation_test_worst.png)

### From masks to measurements (Phase 7)

Two questions, with a protocol written before the analysis: can the model *measure* a tumour,
and is tumour shape related to the genomic subtypes in `data.csv` (the question of Buda et al.,
2019)? Features per patient: volume, number of slices, largest area and number of 3D
components, plus solidity, eccentricity, circularity and extent of the largest tumour section.
Sizes are voxel counts, because the images carry no physical spacing.

**1. The model measures size excellently and shape moderately.** The model's masks were
compared with the manual masks on the 34 held-out patients (validation and test):

| Feature | ICC(2,1) | Agreement (Koo & Li, 2016) |
|---|---:|---|
| Volume | 0.98 | excellent; bias +5%, 95% limits −32% to +43% |
| Largest area / number of slices | 0.99 / 0.96 | excellent |
| Solidity | 0.79 | good |
| Circularity / extent / eccentricity | 0.70 / 0.68 / 0.62 | moderate |
| Number of 3D components | ≈ 0 | unusable: small false alarms count as components |

The largest volume errors (about ±50%) are all on small tumours, the size range that is also
hardest to segment.

**2. Tumour compactness differs between genomic subtypes.** All 55 planned tests were run on the
manual masks of the 110 patients, with Benjamini–Hochberg correction:

- **12 tests remain significant (q < 0.05).** Fewer than one of them is expected to be a false
  positive.
- **The strongest signal is compactness:** solidity, circularity and extent differ between
  RNASeq, CN, COC, Methylation and Oncosign clusters and between the grade codes. The strongest
  pair is solidity × RNASeqCluster (ε² = 0.30, q = 0.0003). In each clustering, one group has
  clearly less compact, more irregular tumours.
- **Volume differs more weakly** (RPPA, Methylation and CN clusters). It remains unrelated to
  grade and histological type, as in the EDA. Age and gender show no association.
- **Four of the five solidity associations reappear with the model's own masks** on the
  held-out patients. No tested feature differs between institutions.

**Read with care.** The genomic clusterings are related to each other (COCCluster integrates
the others), so the 12 results are probably one pattern seen several times. The cluster codes
are undocumented in the dataset, so the groups cannot be named here. With 110 patients and no
independent cohort, these are associations, not causes or predictions.

Full analysis: [notebooks/07_volume_and_genomics.ipynb](notebooks/07_volume_and_genomics.ipynb).

![Tumour volume from the model against the manual masks, and Bland–Altman plot](reports/figures/features_agreement.png)

![p-values of all planned tests; stars: q < 0.05](reports/figures/features_associations.png)

## Limitations

Educational and research project. Not a medical device and not intended for clinical use.

## Citation

Buda M., Saha A., Mazurowski M. A. *Association of genomic subtypes of lower-grade
gliomas with shape features automatically extracted by a deep learning algorithm.*
Computers in Biology and Medicine, 2019, 109: 218–225.
https://doi.org/10.1016/j.compbiomed.2019.05.002
