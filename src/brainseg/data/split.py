"""Patient-level train/val/test split. To build in Phase 3.

Never split by slice: neighbouring slices of one patient are nearly identical,
so a slice-level split leaks test information into training and inflates Dice.

Plan:
- Patient ID = folder name without the scan date (e.g. `TCGA_CS_4941`); check it
  matches the `Patient` column of `data.csv`.
- Split patients with the fractions in `cfg.data`, using a fixed seed; consider
  stratifying by tumour burden so each set has small and large tumours.
- Save the result to `cfg.paths.split_file` (columns: patient_id, split), commit it,
  and reuse it in every experiment so results stay comparable.
"""
