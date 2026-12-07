#!/bin/bash
# Final Group G4: CIFAR-100 SIFRA-v3 under smoothing extraction.
# The three array tasks use formal seeds 7, 42, and 123.
#SBATCH --job-name=sifra_G4_v3
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-G4-v3-%A_%a.out
#SBATCH --error=slurm-sifra-G4-v3-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

ROOT="${SIFRA_ROOT}"
SEEDS=(7 42 123)

# Keep the selected v3 payload separate from original four-bit Group G artifacts.
export SIFRA_BITS_PER_CLASS=6
export SIFRA_VARIANT_TAG=v3-bpc6
export SIFRA_MODEL_GROUP_DIR=${ROOT}/models/sifra_formal_v3/group_G

exec bash ${ROOT}/scripts/run_sifra_group_g_common.sh smoothing sifra "${SEEDS[${SLURM_ARRAY_TASK_ID}]}"
