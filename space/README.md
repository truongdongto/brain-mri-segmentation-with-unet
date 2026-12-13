---
title: Brain MRI LGG Segmentation
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: static
app_file: index.html
pinned: false
short_description: U-Net segmentation of FLAIR abnormality in glioma MRI
---

# Brain MRI segmentation: lower-grade glioma

Interactive demo of a U-Net (ImageNet-pretrained ResNet34 encoder) that outlines the FLAIR
abnormality in brain MRI of lower-grade glioma patients, slice by slice. Mean per-patient 3D
Dice on 17 held-out test patients: 0.87.

The model runs in the browser with ONNX Runtime Web, so no image leaves the visitor's computer.
The JavaScript preprocessing reproduces the Python pipeline exactly: on the three example
scans, the masks are identical to those of the Python package.

- Code, training and evaluation: [GitHub](https://github.com/truongdongto/brain-mri-segmentation-with-unet)
- Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
  (Buda et al., 2019)

**Research and education only. Not a medical device; not for diagnosis or treatment.**
