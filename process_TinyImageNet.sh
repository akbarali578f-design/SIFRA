#!/bin/bash

# Move images from train subdirectories
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

echo "Processing train directories..."
# cd /data1/anonymous/honeytunnel/data/tiny-imagenet-200/
cd /data1/anonymous/honeytunnel/data/tiny-imagenet-200/
for dr in train/*; do
    echo "Processing $dr..."
    mv "$dr/images"/* "$dr/"
    rmdir "$dr/images"
done

# Move images from val directory based on annotations
cd /data1/anonymous/honeytunnel/data/tiny-imagenet-200/val
echo "Processing val directory..."
while read -r fname label remainder; do
    echo "Moving $fname to val2/$label..."
    mkdir -p "val2/$label"
    mv "images/$fname" "val2/$label/"
done < val_annotations.txt

echo "Process completed."
