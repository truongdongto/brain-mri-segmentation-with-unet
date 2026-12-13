---
title: Brain MRI LGG Segmentation
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: U-Net segmentation of FLAIR abnormality in glioma MRI
---

# Brain MRI segmentation: lower-grade glioma

Interactive demo of a U-Net (ImageNet-pretrained ResNet34 encoder) that outlines the FLAIR
abnormality in brain MRI of lower-grade glioma patients, slice by slice, and measures the
tumour (volume, compactness). Mean per-patient 3D Dice on 17 held-out test patients: 0.87.

- Code, training and evaluation: [GitHub](https://github.com/truongdongto/brain-mri-segmentation-with-unet)
- Data: [LGG MRI Segmentation](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)
  (Buda et al., 2019)

**Research and education only. Not a medical device; not for diagnosis or treatment.**
