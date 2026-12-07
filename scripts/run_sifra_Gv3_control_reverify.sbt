#!/bin/bash
# Reverify the six existing No Defense CIFAR-100 artifacts (G1 naive and G4 smoothing)
# under the selected 6-bit/class codebook. This does not perform extraction training.
#SBATCH --job-name=sifra_Gv3_ctrl
#SBATCH --array=0-2%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-Gv3-ctrl-%A_%a.out
#SBATCH --error=slurm-sifra-Gv3-ctrl-%A_%a.err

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

exec bash ${ROOT}/scripts/run_sifra_Gv3_control_reverify_common.sh "${SEEDS[${SLURM_ARRAY_TASK_ID}]}"
