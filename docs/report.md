# Segmenting and measuring lower-grade gliomas in brain MRI

*A technical report on a U-Net pipeline evaluated with fixed decision rules.*
[README](../README.md) · [Live demo](https://huggingface.co/spaces/truongdongto/brain-mri-lgg-segmentation) · [Detailed results](results.md) · [Usage](usage.md)

## Summary

This project segments the FLAIR abnormality in brain MRI of 110 lower-grade glioma patients, then
uses the segmentations to measure tumours and test whether tumour shape relates to genomic
subtype. Decisions were made on 17 validation patients, with each configuration trained three
times and a decision rule fixed before the results. A separate set of 17 test patients was
evaluated once, at the end.

The chosen model is a U-Net with an ImageNet-pretrained ResNet34 encoder, trained with a
tumour-weighted slice sampler and the Focal Tversky loss. It reaches a mean per-patient 3D Dice
of **0.871 ± 0.001** on the test set (95% CI over patients 0.836–0.903). A U-Net trained from
scratch reaches 0.808 ± 0.025.

The volumes measured from the model's masks agree with the manual ones (ICC 0.98). Tumour
compactness differs between genomic subtypes: 12 of 55 planned tests remain significant after
false-discovery-rate correction. The model also runs in the browser, through an ONNX export
whose preprocessing reproduces the Python pipeline exactly.

![Three test patients never seen in training; green: manual mask, red: model](../reports/figures/overview_examples.png)

*Figure 1. The chosen model on three test patients: a typical case, the easiest and the hardest
(a small tumour). Green: manual mask; red: model.*

## 1. Problem and data

Lower-grade gliomas are brain tumours that appear as abnormal signal on FLAIR MRI. Outlining
them by hand is slow, and their size and shape are of clinical and biological interest. The
[LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
dataset (Buda et al., 2019) provides:

- 110 patients of The Cancer Genome Atlas lower-grade glioma collection, one scan each;
- 3,929 axial slices of 256 × 256 pixels, with three channels: pre-contrast, FLAIR and
  post-contrast;
- a manual mask of the FLAIR abnormality on every slice;
- a table of clinical variables and genomic clusters per patient.

The task is to predict the mask of each slice. The headline metric is the **per-patient 3D
Dice**: true and false positives are summed over a patient's whole scan, and the Dice is then
averaged over patients. Every patient therefore counts equally, and empty slices cannot inflate
the score.

## 2. What the data analysis decided

The exploratory analysis ([notebook 01](../notebooks/01_eda.ipynb)) was written to drive
concrete decisions:

| Finding | Decision |
|---|---|
| 65% of slices contain no tumour, and tumour is 1.0% of all pixels. | Dice-based losses; per-patient metrics; false alarms on empty slices reported separately. |
| Tumour volume varies 45× between patients. On 23% of tumour slices the tumour covers less than 1% of the image, mostly at the top or bottom edge of a lesion. | Split stratified by tumour volume; results reported by tumour size. |
| FLAIR separates tumour from other head tissue (AUC 0.82); the two other sequences are at chance level, and 10 scans lack one or both of them (replaced by FLAIR in the dataset). | Keep the three channels as provided, and test a FLAIR-only 2.5D input as an experiment. |
| FLAIR brightness differs 4.5× between scans, and institution does not explain it. | Z-score each scan with its own statistics, inside the head region. |
| Heads are centred, and tumours are evenly split between hemispheres (54% / 46%). | Horizontal flips and small affine transforms as augmentation; no vertical flips. |
| Stratifying by volume alone left one institution out of the validation set. | Stratify by volume tertile × institution. |

## 3. Methods

**Split.** The split is by patient (seed 42): 76 training, 17 validation and 17 test patients
(2,729 / 594 / 606 slices). It is saved in `data/splits.csv` and reused by every run. Every
large institution appears in every split.

**Preprocessing.** Each scan is z-scored per channel. The mean and standard deviation come from
the head region (any channel above the background level, with holes filled), pooled over all
slices of the scan, and the z-scores are clipped to ±5. No information crosses scans, so none
crosses splits.

**Models.**
- *Baseline:* a U-Net written from scratch (Ronneberger et al., 2015), with 4 levels starting at
  32 channels (7.8M parameters).
- *Pretrained encoder:* a U-Net with an ImageNet-pretrained ResNet34 encoder (He et al., 2016;
  `segmentation_models_pytorch`), with 24.4M parameters.
- Both start their output bias at the tumour prior of 1% (Lin et al., 2017), so that early
  training is not dominated by the background.

**Training.**
- AdamW (learning rate 10⁻³, halved when validation Dice stalls), batch size 16, up to 50
  epochs, mixed precision on Kaggle T4 GPUs.
- The checkpoint with the best validation 3D Dice is kept.
- The baseline uses BCE plus soft Dice. The alternatives tested are the Focal Tversky loss
  (Abraham & Khan, 2019; α = 0.7, β = 0.3, γ = 0.75), which penalises missed tumour more than
  false alarms, and a sampler that draws tumour slices half of the time.

**Experimental protocol.**
- Each configuration was trained with seeds 42, 43 and 44.
- A change was kept only if its mean validation gain exceeded **twice the reference's standard
  deviation over seeds**, and the **bootstrap 95% CI of the per-patient gain excluded 0**.
- Rounds 1 and 2 changed one thing in the baseline at a time; a final round combined what
  passed.
- The inference pipeline (test-time augmentation, threshold, post-processing) was then tuned on
  validation, step by step, under a similar rule fixed in advance.
- Only then was the test set opened. The notebook that does so refuses to run until the chosen
  settings are committed.

**Measurement and association analysis.** The analysis was planned before it was run.
- *Features per patient:* volume, number of slices, largest section, number of 3D components,
  and the solidity, circularity, eccentricity and extent of the largest section.
- *Agreement:* features from the model's masks and the manual masks were compared on the 34
  held-out patients, with ICC(2,1) (Shrout & Fleiss, 1979) and Bland–Altman limits (Bland &
  Altman, 1986).
- *Associations:* the features of the manual masks were tested against 11 clinical and genomic
  variables on all 110 patients: Kruskal–Wallis or Mann–Whitney for groups, Spearman for age,
  each with an effect size. Benjamini–Hochberg correction (Benjamini & Hochberg, 1995) was
  applied over all 55 tests.

## 4. Results

### 4.1 Baseline

Over three seeds, the baseline reaches a validation 3D Dice of 0.738 ± 0.031. Its errors are
systematic:
- **Under-segmentation:** pixel recall is 0.77 against a precision of 0.81. On the worst
  patients, it outlines the bright core of the lesion and misses its fainter parts.
- **Small tumours:** it misses 15 of 191 tumour slices per run, mostly small ones.

These two weaknesses defined the experiments.

### 4.2 One change at a time

| Experiment | Validation 3D Dice | Gain [95% CI] | Recall | Missed tumour slices |
|---|---:|---:|---:|---:|
| Baseline | 0.738 ± 0.031 | | 0.77 | 15.0 |
| Focal Tversky loss | 0.797 ± 0.033 | +0.059 [0.020, 0.104] | 0.87 | 12.3 |
| **Tumour-weighted sampler** | **0.822 ± 0.013** | **+0.084 [0.042, 0.133]** | 0.84 | 9.3 |
| No augmentation | 0.771 ± 0.024 | +0.033 [0.014, 0.054] | 0.76 | 15.3 |
| **Pretrained ResNet34 encoder** | **0.836 ± 0.008** | **+0.098 [0.053, 0.153]** | 0.84 | 14.3 |
| 2.5D FLAIR input (slices z−1, z, z+1) | 0.784 ± 0.015 | +0.046 [−0.002, 0.104] | 0.83 | 11.3 |

**Two changes passed the rule, and they fix different errors:**
- The pretrained encoder is the most precise model and cuts false alarms on empty slices from
  13.8% to 3.5%, but it misses as many tumour slices as the baseline.
- The sampler misses 38% fewer tumour slices and raises Dice on small tumours from 0.47 to 0.58.

**Focal Tversky did what it was designed for:** recall rose from 0.77 to 0.87 at unchanged
precision. Its gain, however, stayed just below the threshold.

**Early stopping biased the first comparisons.** With a patience of 10 epochs, it stopped all
three baseline runs early (after 21, 39 and 41 epochs), on validation scores that swing by up to
0.04 between epochs. Comparing all runs over their first 21 epochs separated real gains from
longer training. The encoder (0.815) and the sampler (0.745) still clearly led the baseline
(0.714), while Focal Tversky did not (0.719). The final round therefore trained every run for
the full 50 epochs.

![Validation 3D Dice per seed for each experiment](../reports/figures/experiments_seeds.png)

*Figure 2. Validation 3D Dice of each seed (dots) and their mean (bar); dashed line: the
baseline mean plus two standard deviations.*

### 4.3 Combinations and the choice of model

| Configuration (50 epochs each) | Validation 3D Dice | Gain [95% CI] | Missed tumour slices |
|---|---:|---:|---:|
| Pretrained encoder alone (reference) | 0.832 ± 0.021 | | 14.3 |
| + sampler | 0.848 ± 0.004 | +0.016 [0.002, 0.029] | 11.0 |
| + sampler + Focal Tversky | 0.851 ± 0.002 | +0.019 [0.009, 0.031] | 8.7 |

Both combinations improved 14–15 of 17 patients and were much more stable over seeds. Their
gains, however, were only 0.8–0.9 times the reference's spread, not twice. The final choice,
**encoder + sampler + Focal Tversky**, is therefore documented as a judgement, for three
reasons:
- the candidates share the same architecture and inference cost;
- it is the most stable over seeds;
- it addresses both baseline weaknesses: missed slices fall from 14.3 to 8.7, and Dice on small
  tumours reaches 0.63.

Because the evidence was weaker, the encoder alone is reported next to it on the test set.

### 4.4 Inference pipeline

None of the post-training steps passed the rule (≥ 0.005 gain, for every seed, without missing
more tumour slices):
- **Test-time augmentation** with horizontal flips changed the 3D Dice by −0.0007.
- **The threshold** changed it by at most 0.0004 between 0.30 and 0.70, because the predicted
  probabilities are close to 0 or 1.
- **Keeping only the largest 3D component** raised the Dice by 0.010 and removed 83% of false
  alarms, but it deleted real tumour on 2.7 slices per run. Under the rule, which ranks a missed
  tumour above a false alarm, it was rejected.
- **Removing components below 250 voxels** was harmless but gained only 0.003.

The model is therefore used as trained: threshold 0.5, no TTA, no post-processing.

### 4.5 Test set

| Model | Test 3D Dice | 95% CI | 3D IoU | Missed tumour slices (of 206) | False alarms (of 400 empty slices) |
|---|---:|---:|---:|---:|---:|
| Baseline | 0.808 ± 0.025 | [0.764, 0.849] | 0.689 | 8.7 | 9.9% |
| Pretrained encoder alone | 0.855 ± 0.017 | [0.816, 0.892] | 0.756 | 11.3 | 2.8% |
| **Chosen model** | **0.871 ± 0.001** | **[0.836, 0.903]** | **0.778** | **5.3** | 4.5% |

- **The validation ranking holds on unseen patients.** The chosen model's gain over the encoder
  alone is similar to that on validation (+0.016 against +0.019), and it again misses half as
  many tumour slices.
- **Smaller tumours remain the hardest, but improved most.** On tumours covering less than 0.5%
  of the image, Dice rises from 0.39 (baseline) to 0.47 (encoder) and 0.58 (chosen model).
- **No lesion is missed:** every test patient scores between 0.73 and 0.96. The worst are the
  two smallest tumours and the largest, most diffuse one. The remaining errors lie at faint
  margins, darker pockets inside lesions, and lesion edges.
- **Test scores are higher than validation for every model** (+0.02 to +0.07). The test split
  happens to contain no very hard case (worst patient 0.73, against 0.63 on validation). With 17
  patients per split, a fair summary is a 3D Dice of about 0.85–0.87.

![Per-patient 3D Dice on validation and test](../reports/figures/evaluation_test_per_patient.png)

*Figure 3. Per-patient 3D Dice (mean over seeds) on validation and test, for each model and
pipeline.*

### 4.6 Measuring tumours

| Feature (34 held-out patients) | ICC(2,1) | Agreement (Koo & Li, 2016) |
|---|---:|---|
| Volume | 0.98 | excellent; bias +5%, 95% limits −32% to +43% |
| Largest section / number of slices | 0.99 / 0.96 | excellent |
| Solidity | 0.79 | good |
| Circularity / extent / eccentricity | 0.70 / 0.68 / 0.62 | moderate |
| Number of 3D components | ≈ 0 | unusable |

**Size is measured excellently.** The largest relative volume errors (about ±50%) all occur on
small tumours.

**Shape ratios are measured less well.** They depend on boundary detail, exactly where the
remaining errors lie.

**Multifocality cannot be read from the raw masks.** Every small false alarm counts as one more
component.

![Model against manual tumour volume, and Bland–Altman plot](../reports/figures/features_agreement.png)

*Figure 4. Tumour volume from the model's masks against the manual masks, and the relative
Bland–Altman plot (bias and 95% limits of agreement).*

### 4.7 Shape and genomic subtypes

Of the 55 planned tests on the manual masks of 110 patients, **12 remain significant after
correction** (q < 0.05). Fewer than one of them is expected to be a false positive.

- **Compactness carries most of the signal.** Solidity, circularity and extent differ between
  the RNASeq, copy-number, COC, methylation and Oncosign clusters, and between the two grade
  codes. The strongest pair is solidity × RNASeq cluster (ε² = 0.30, q = 0.0003). In each
  clustering, one group has clearly less compact, more irregular tumours.
- **Volume differs more weakly**, between the RPPA, methylation and copy-number clusters.
- **Nothing relates to age, gender or histological type.**
- **Robustness:** with the model's own masks on the 34 held-out patients, four of the five
  solidity associations still reach p < 0.05 (uncorrected, since this is a check). No tested
  feature differs between institutions.

![p-values of the 55 planned tests](../reports/figures/features_associations.png)

*Figure 5. Uncorrected p-value of each planned test; stars mark q < 0.05 after Benjamini–Hochberg
correction.*

These results agree with the premise of Buda et al. (2019), that tumour shape relates to genomic
subtype. They are not a replication of that study's numbers: the features and tests differ.
The genomic clusterings are themselves related, so the 12 results are likely one pattern seen
several times rather than 12 independent findings.

### 4.8 In-browser demo

The model is exported to ONNX (largest logit difference from PyTorch: 1 × 10⁻⁵; identical masks
on the example scans). It runs in a static web page with ONNX Runtime Web, so no image leaves
the visitor's computer.

The preprocessing was ported to JavaScript, including the hole filling of the head region and
float32 rounding identical to NumPy. Run with Node on the three examples, it gives the same
model input, the same masks and the same Dice as the Python package.

## 5. Discussion

**What helped, and why.** The two successful changes target the two errors found in the
baseline:
- ImageNet pretraining gives better features from only 76 training patients and removes false
  alarms.
- Oversampling tumour slices teaches the model the small, faint sections it used to miss.
- Focal Tversky trades a little precision for recall, which mattered once the encoder had made
  the model precise.

**Methodological lessons.**
- *One run is not a result.* The baseline's three seeds span 0.708–0.770, and the single
  Phase 4 run (0.760) sits inside that range.
- *Early stopping can bias comparisons.* Runs that stop on noise get less training than others.
- *Validation sets this small make every extra comparison a chance to fit noise.* For that
  reason, the 2.5D input and other variants were not pursued further.
- *A rule fixed in advance can say no.* This happened for the final combination and for the
  post-processing step, and both are reported as such.

**Comparison with the literature.** Buda et al. (2019) report a mean Dice of 82% on this
dataset. This model reaches 87.1% on test and 85.1% on validation. Their split, preprocessing
and evaluation differ, so the comparison is only indicative.

## 6. Limitations

- **Small data.** 110 patients from a single public dataset, and 17 patients each for
  validation and test. There is no external cohort.
- **2D model.** It sees one slice at a time, and the images carry no physical spacing, so
  volumes are voxel counts.
- **Unnamed groups.** The genomic and grade codes are undocumented in the dataset, so the
  associations cannot be interpreted clinically here. They are associations, neither causal nor
  predictive.
- **Not a medical device.** The model is not intended for clinical use.

## 7. Future work

- Cross-validation over all 93 non-test patients, to replace the small validation set.
- 2.5D or 3D context on top of the pretrained encoder.
- Validation on an external dataset such as BraTS.
- Calibrated uncertainty maps, for example from the spread across seeds.
- Post-processing that removes false alarms without deleting real tumour, for instance by
  combining component size with the model's confidence.

## 8. Reproducibility

All code, configurations and the patient split are in this repository. Each phase has a notebook
with its outputs. Training used free Kaggle T4 GPUs, about 10 GPU-hours in total
([notebooks/kaggle_experiments.ipynb](../notebooks/kaggle_experiments.ipynb)). The analyses run
on a CPU, and 156 tests run on synthetic data without the dataset. See [usage.md](usage.md) for
the commands.

## References

- Abraham N., Khan N. M. A novel Focal Tversky loss function with improved attention U-Net for
  lesion segmentation. *IEEE ISBI*, 2019.
- Benjamini Y., Hochberg Y. Controlling the false discovery rate: a practical and powerful
  approach to multiple testing. *Journal of the Royal Statistical Society B*, 1995.
- Bland J. M., Altman D. G. Statistical methods for assessing agreement between two methods of
  clinical measurement. *The Lancet*, 1986.
- Buda M., Saha A., Mazurowski M. A. Association of genomic subtypes of lower-grade gliomas with
  shape features automatically extracted by a deep learning algorithm. *Computers in Biology
  and Medicine*, 2019, 109: 218–225.
- He K., Zhang X., Ren S., Sun J. Deep residual learning for image recognition. *CVPR*, 2016.
- Iakubovskii P. Segmentation Models Pytorch. GitHub repository, 2019.
- Koo T. K., Li M. Y. A guideline of selecting and reporting intraclass correlation coefficients
  for reliability research. *Journal of Chiropractic Medicine*, 2016.
- Lin T.-Y., Goyal P., Girshick R., He K., Dollár P. Focal loss for dense object detection.
  *ICCV*, 2017.
- Ronneberger O., Fischer P., Brox T. U-Net: convolutional networks for biomedical image
  segmentation. *MICCAI*, 2015.
- Shrout P. E., Fleiss J. L. Intraclass correlations: uses in assessing rater reliability.
  *Psychological Bulletin*, 1979.
