"""Segmentation metrics. To build in Phase 4.

Decide and document these conventions; they change the reported numbers:
- Empty masks: if prediction and ground truth are both empty, Dice = IoU = 1.0.
- Aggregation: report slice-level mean Dice and patient-level (3D) Dice.
- Thresholding: probabilities become a binary mask at `cfg.train.threshold`,
  tuned on the validation set only.
Pixel accuracy is not useful here: about 99% of pixels are background.
"""
