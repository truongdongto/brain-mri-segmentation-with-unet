"""Loss functions, selected by `cfg.train.loss`. To build in Phase 4–5.

- bce: BCEWithLogitsLoss
- dice: soft Dice loss
- bce_dice: weighted sum of the two (the baseline)
- focal_tversky: for small lesions and class imbalance (Phase 5 ablation)
"""
