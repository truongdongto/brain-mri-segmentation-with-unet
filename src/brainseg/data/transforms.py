"""Albumentations pipelines. To build in Phase 3.

- Train: flips, small rotations/shifts, elastic transform, brightness/contrast,
  then normalisation. Spatial transforms must be applied to image and mask together.
- Val/test: normalisation only.
- Choose normalisation (per-channel z-score or min-max) from what EDA shows about
  intensity differences between patients.
"""
