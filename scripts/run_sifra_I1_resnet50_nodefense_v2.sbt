#!/bin/bash
# Matched ResNet-50 follow-up control.  The only difference from I1 is the
# longer, slower-decaying substitute-training schedule.
#SBATCH --job-name=sifra_I1_r50v2
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-I1-v2-%A_%a.out
#SBATCH --error=slurm-sifra-I1-v2-%A_%a.err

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
export SIFRA_EPOCHS=100
export SIFRA_TRAIN_LR=0.01
export SIFRA_LR_STEP=30
export SIFRA_LR_GAMMA=0.5
export SIFRA_MODEL_GROUP_DIR=${ROOT}/models/sifra_formal/group_I_v2

exec bash "${ROOT}/scripts/run_sifra_group_i_common.sh" nodefense "${SEEDS[${SLURM_ARRAY_TASK_ID}]}"
