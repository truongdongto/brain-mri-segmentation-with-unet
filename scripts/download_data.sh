#!/usr/bin/env bash
# Download the LGG MRI Segmentation dataset (Buda et al., 2019) from Kaggle into data/raw/.
#
# Needs a Kaggle API token: kaggle.com -> Settings -> API -> "Create New Token",
# saved as ~/.kaggle/kaggle.json (chmod 600), or KAGGLE_USERNAME / KAGGLE_KEY set.
set -euo pipefail

cd "$(dirname "$0")/.."
DATASET="mateuszbuda/lgg-mri-segmentation"
DEST="data/raw"
DATA_DIR="$DEST/kaggle_3m"

if [[ -f "$DATA_DIR/data.csv" ]]; then
  echo "Dataset already present in $DATA_DIR, skipping download."
  exit 0
fi

if command -v kaggle >/dev/null 2>&1; then
  KAGGLE=(kaggle)
else
  KAGGLE=(uv run kaggle)
fi

mkdir -p "$DEST"
"${KAGGLE[@]}" datasets download "$DATASET" -p "$DEST" --unzip

if [[ ! -d "$DATA_DIR" ]]; then
  echo "Expected $DATA_DIR after unzipping, but found:" >&2
  ls "$DEST" >&2
  exit 1
fi

if [[ -d "$DEST/lgg-mri-segmentation" ]]; then
  echo "Note: $DEST/lgg-mri-segmentation/ also exists. If it duplicates kaggle_3m/,"
  echo "      you can delete it to save disk space."
fi

n_scans=$(find "$DATA_DIR" -mindepth 1 -maxdepth 1 -type d | wc -l | tr -d ' ')
n_masks=$(find "$DATA_DIR" -name '*_mask.tif' | wc -l | tr -d ' ')
echo "Done: $n_scans patient folders and $n_masks masks in $DATA_DIR"
