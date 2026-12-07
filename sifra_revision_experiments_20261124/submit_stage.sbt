#!/bin/bash
#SBATCH --job-name=sifra_review_stage
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:4090:1
#SBATCH --time=12:00:00
#SBATCH --output=sifra-stage-%j.out
#SBATCH --error=sifra-stage-%j.err
# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
ACTION=${1:-preflight}
case "${ACTION}" in preflight|prepare|smoke|summary) ;; *) echo "Invalid stage" >&2; exit 2;; esac
: "${SIFRA_REV_CONFIG:?Set this to the absolute path of revision_config.json}"
PYTHON=${SIFRA_PYTHON:-python}
echo "[STAGE] ${ACTION} $(date -Is)"
"${PYTHON}" run_sifra_revision.py "${ACTION}" --config "${SIFRA_REV_CONFIG}"
