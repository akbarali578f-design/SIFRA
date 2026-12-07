#!/bin/bash
#SBATCH --job-name=sifra_D5
#SBATCH --array=0-4%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-D5-%A_%a.out
#SBATCH --error=slurm-sifra-D5-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
USERS=(user-0236 user-0350 user-0478 user-0737 user-0947)
TASK=${SLURM_ARRAY_TASK_ID}
exec bash "${SIFRA_ROOT}/scripts/run_sifra_group_d_multiuser_common.sh" "${USERS[${TASK}]}"
