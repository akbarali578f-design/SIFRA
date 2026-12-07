#!/bin/bash
#SBATCH --job-name=sifra_Gv3_pilot
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-Gv3-pilot-%A_%a.out
#SBATCH --error=slurm-sifra-Gv3-pilot-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

ROOT="${SIFRA_ROOT}"
BITS_PER_CLASS=(4 6 8)
TASK=${SLURM_ARRAY_TASK_ID}
BPC=${BITS_PER_CLASS[${TASK}]}

export SIFRA_BITS_PER_CLASS=${BPC}
export SIFRA_VARIANT_TAG=v3pilot-bpc${BPC}
export SIFRA_MODEL_GROUP_DIR=${ROOT}/models/sifra_pilot/group_G_v3

exec bash ${ROOT}/scripts/run_sifra_group_g_common.sh smoothing sifra 2026
