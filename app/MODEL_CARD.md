---
library_name: pytorch
pipeline_tag: image-segmentation
tags:
  - medical-imaging
  - mri
  - brain-tumor
  - segmentation
  - u-net
---

# U-Net (ResNet34) for FLAIR abnormality segmentation in lower-grade glioma MRI

Segments the FLAIR abnormality on axial brain MRI slices of lower-grade glioma patients. Part of
the project [brain-mri-segmentation-with-unet](https://github.com/truongdongto/brain-mri-segmentation-with-unet),
which documents the data analysis, experiments and evaluation behind every number below.

## Model

- U-Net from `segmentation_models_pytorch` with an ImageNet-pretrained ResNet34 encoder
  (24.4M parameters); one output channel (tumour logit).
- Trained with a tumour-weighted slice sampler (half of the slices drawn contain tumour) and the
  Focal Tversky loss (α = 0.7, β = 0.3, γ = 0.75); AdamW, 50 epochs, seed 42, on a Kaggle T4.
- Chosen in a pre-planned comparison of loss functions, sampling, a pretrained encoder and a
  2.5D input, each run with three seeds.

## Input and preprocessing

One axial slice at a time: 256 × 256, three channels (pre-contrast, FLAIR, post-contrast) as in
the LGG MRI Segmentation dataset. Each scan is z-scored per channel with its own mean and
standard deviation, computed inside the head region over all of its slices, then clipped to
±5. A pixel is tumour when the sigmoid of the logit is at least 0.5. Use `brainseg.inference.
Segmenter` from the project, which reproduces this exactly.

The checkpoint (`model.pt`) holds the weights (`model`), the full training configuration
(`config`) and the validation metrics of the saved epoch (`metrics`). `model.onnx` is the same
network for ONNX Runtime: input `image` (N x 3 x 256 x 256, z-scored as above), output `logits`
(N x 1 x 256 x 256); on the example scans its masks are identical to those of PyTorch. The
[demo Space](https://huggingface.co/spaces/truongdongto/brain-mri-lgg-segmentation) runs it in
the browser.

## Evaluation

Patient-level split of the 110 patients: 76 train, 17 validation, 17 test. Metric: per-patient
3D Dice (true and false positives summed over the scan), averaged over patients.

| | Validation | Test |
|---|---:|---:|
| This checkpoint (seed 42) | 0.850 | 0.870 |
| Same configuration, 3 seeds | 0.851 ± 0.002 | 0.871 ± 0.001 |
| Baseline U-Net from scratch, 3 seeds | 0.738 ± 0.031 | 0.808 ± 0.025 |

The test set was evaluated once, after every choice had been made on validation. Remaining
errors lie at faint lesion margins and on small tumours.

## Intended use and limitations

- **Research and education only. Not a medical device; not for diagnosis or treatment.**
- Trained on 76 patients of a single public dataset (TCGA lower-grade glioma, via TCIA); it may
  fail on other scanners, protocols, image formats or diseases.
- Works on 2D slices; volumes are counted in voxels, since the images carry no physical spacing.
- Check the terms of use of the LGG MRI Segmentation dataset and of TCIA before reusing the
  model or its outputs.

## Citation

Data and task: Buda M., Saha A., Mazurowski M. A. *Association of genomic subtypes of
lower-grade gliomas with shape features automatically extracted by a deep learning algorithm.*
Computers in Biology and Medicine, 2019, 109: 218–225.
