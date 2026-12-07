#!/bin/bash
# Three strength settings for the redundant 30-logical-bit / 40-carrier design.
#SBATCH --job-name=sifra_HAR2
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-HAR2-%A_%a.out
#SBATCH --error=slurm-sifra-HAR2-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
ROOT="${SIFRA_ROOT}"
MIX_STRENGTH=(0.20 0.30 0.40)
exec bash ${ROOT}/scripts/run_sifra_group_h_arv2_common.sh "${MIX_STRENGTH[${SLURM_ARRAY_TASK_ID}]}" 7
