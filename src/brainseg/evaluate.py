"""Test-set evaluation of a trained run. To build in Phase 6.

Load the best checkpoint and its config from a run directory, predict every test
patient, and save per-slice and per-patient metrics (Dice, IoU, tumour area,
detection sensitivity/specificity) as CSV for the error-analysis notebook.
Run it on the test set once, at the end, with the final model.
"""
