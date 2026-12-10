"""PyTorch Dataset for the LGG MRI slices. To build in Phase 3.

Expected layout of `data/raw/kaggle_3m/` (confirm during EDA):

    TCGA_CS_4941_19960909/               one folder per patient scan
        TCGA_CS_4941_19960909_1.tif      256x256x3: pre-contrast, FLAIR, post-contrast
        TCGA_CS_4941_19960909_1_mask.tif binary FLAIR abnormality mask
        ...
    data.csv                             clinical data and genomic clusters per patient

Build on `brainseg.data.index`: `build_slice_index` already lists the slices in
numeric order (`_2` before `_10`) and `read_image` loads them without reordering channels.

Pitfalls to handle:
- Convert the mask to {0, 1} (the EDA shows how it is stored, e.g. 0/255).
- Return the patient ID and slice index with each sample so predictions can be
  regrouped per patient during evaluation.
"""
