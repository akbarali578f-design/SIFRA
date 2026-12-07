#!/bin/bash
#SBATCH --job-name=sifra_review_train
#SBATCH --array=0-35%4
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:4090:1
#SBATCH --time=24:00:00
#SBATCH --output=sifra-train-%A_%a.out
#SBATCH --error=sifra-train-%A_%a.err
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
: "${SIFRA_REV_CONFIG:?Set this to the absolute path of revision_config.json}"
PYTHON=${SIFRA_PYTHON:-python}
echo "[TRAIN_ARRAY] ${SLURM_ARRAY_JOB_ID:?} index=${SLURM_ARRAY_TASK_ID:?} $(date -Is)"
"${PYTHON}" run_sifra_revision.py run --config "${SIFRA_REV_CONFIG}" --index "${SLURM_ARRAY_TASK_ID}"
