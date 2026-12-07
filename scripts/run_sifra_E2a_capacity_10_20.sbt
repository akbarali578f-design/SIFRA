#!/bin/bash
#SBATCH --job-name=sifra_E2a_capacity
#SBATCH --array=0-5%2
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:4090:1
#SBATCH --output=slurm-sifra-E2a-%A_%a.out
#SBATCH --error=slurm-sifra-E2a-%A_%a.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
BITS_PER_CLASS=(1 1 1 2 2 2)
PAYLOAD_BITS=(10 10 10 20 20 20)
SEEDS=(7 42 123 7 42 123)
TASK=${SLURM_ARRAY_TASK_ID}
BPC=${BITS_PER_CLASS[${TASK}]}
PAYLOAD=${PAYLOAD_BITS[${TASK}]}
SEED=${SEEDS[${TASK}]}
LABEL=E2-capacity-p${PAYLOAD}
exec bash "${SIFRA_ROOT}/scripts/run_sifra_group_e_extraction_common.sh" \
  "${LABEL}" "${SEED}" 0.20 "${PAYLOAD}" "${BPC}" 0.20 0.80
