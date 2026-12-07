#!/bin/bash
#SBATCH --job-name=sifra2_preflight
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra2-preflight-%j.out
#SBATCH --error=slurm-sifra2-preflight-%j.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
VICTIM=${ROOT}/models/victim/CIFAR10-vgg16_bn-native-formal-201879
OUT=${ROOT}/results/sifra_v2_preflight-${SLURM_JOB_ID}
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
"${PYTHON}" scripts/sifra_v2_preflight.py --victim "${VICTIM}" --out-dir "${OUT}"
