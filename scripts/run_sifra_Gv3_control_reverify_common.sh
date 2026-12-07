#!/bin/bash

# Re-evaluate existing CIFAR-100 No Defense runs with the 6-bit/class v3 codebook.
# No substitute is retrained. Reports are isolated so formal v2 evidence is preserved.
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

if [[ $# -ne 1 || ! "$1" =~ ^[0-9]+$ ]]; then
  echo "Usage: $0 <seed>"
  exit 2
fi

SEED=$1
ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
SOURCE_ROOT=${ROOT}/models/sifra_formal/group_G
ARTIFACT_ROOT=${ROOT}/models/sifra_formal_v3/group_G_control_reverify
SECRET="${SIFRA_SECRET:?Set SIFRA_SECRET to your own matching research key}"
BITS_PER_CLASS=6
PAYLOAD_BITS=600
BUDGET=50000

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

find_completed_run() {
  local prefix=$1
  local candidate
  while IFS= read -r candidate; do
    if [[ -s "${candidate}/transferset.pickle" && -s "${candidate}/checkpoint.${BUDGET}.pth.tar" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done < <(find "${SOURCE_ROOT}" -maxdepth 1 -type d \
    -name "${prefix}-CIFAR100-B${BUDGET}-E30-S${SEED}-*" -print | sort -Vr)
  return 1
}

for prefix in G1-nodefense G4-smoothing-nodefense; do
  model_dir=$(find_completed_run "${prefix}") || {
    echo "No completed source run found for ${prefix}, seed ${SEED}"
    exit 1
  }
  artifact_dir=${ARTIFACT_ROOT}/${prefix}-v3-bpc6-CIFAR100-S${SEED}
  mkdir -p "${artifact_dir}"

  echo "===== Reverify ${prefix}, seed=${SEED} ====="
  echo "Model: ${model_dir}"
  echo "Artifacts: ${artifact_dir}"
  "${PYTHON}" scripts/verify_sifra_general.py "${model_dir}" \
    --artifact-dir "${artifact_dir}" --source transfer --budget "${BUDGET}" \
    --model-arch vgg16_bn --test-dataset CIFAR100 --queryset TinyImageNet200 \
    --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
    --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only
  "${PYTHON}" scripts/verify_sifra_general.py "${model_dir}" \
    --artifact-dir "${artifact_dir}" --source substitute --budget "${BUDGET}" \
    --model-arch vgg16_bn --test-dataset CIFAR100 --queryset TinyImageNet200 \
    --secret "${SECRET}" --candidate-count 1000 --payload-bits "${PAYLOAD_BITS}" \
    --bits-per-class "${BITS_PER_CLASS}" --minimum-trials 100 --report-only

  test -s "${artifact_dir}/sifra_general_transfer_verification.json"
  test -s "${artifact_dir}/sifra_general_substitute_verification.json"
done
