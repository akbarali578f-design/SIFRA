#!/bin/bash
# Formal CIFAR-100 v3: 6-bit/class posterior fingerprint under smoothing extraction.
#SBATCH --job-name=sifra_Gv3_smooth
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-Gv3-smooth-%A_%a.out
#SBATCH --error=slurm-sifra-Gv3-smooth-%A_%a.err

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

export SIFRA_BITS_PER_CLASS=6
export SIFRA_VARIANT_TAG=v3-bpc6
export SIFRA_MODEL_GROUP_DIR=${ROOT}/models/sifra_formal_v3/group_G

exec bash ${ROOT}/scripts/run_sifra_group_g_common.sh smoothing sifra "${SEEDS[${SLURM_ARRAY_TASK_ID}]}"
