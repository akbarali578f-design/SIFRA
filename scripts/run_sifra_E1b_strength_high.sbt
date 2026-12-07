#!/bin/bash
#SBATCH --job-name=sifra_E1b_strength
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-E1b-%A_%a.out
#SBATCH --error=slurm-sifra-E1b-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
SEEDS=(7 42 123)
SEED=${SEEDS[${SLURM_ARRAY_TASK_ID}]}
exec bash "${SIFRA_ROOT}/scripts/run_sifra_group_e_extraction_common.sh" \
  E1-strength-s0.40 "${SEED}" 0.40 40 4 0.20 0.80
