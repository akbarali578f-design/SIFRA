#!/bin/bash
#SBATCH --job-name=sifra_E6_fig
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-E6-%j.out
#SBATCH --error=slurm-sifra-E6-%j.err

# Locate the SIFRA project for local or Slurm execution.
_SIFRA_START="${SIFRA_ROOT:-${SLURM_SUBMIT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}}"
while [[ ! -f "${_SIFRA_START}/scripts/sifra_paths.sh" ]]; do
  [[ "${_SIFRA_START}" != / ]] || { echo "Set SIFRA_ROOT to the project directory" >&2; exit 2; }
  _SIFRA_START="$(dirname -- "${_SIFRA_START}")"
done
source "${_SIFRA_START}/scripts/sifra_paths.sh"

set -euo pipefail

ROOT="${SIFRA_ROOT}"
PYTHON="${SIFRA_PYTHON:-python}"
RESULT=${ROOT}/results/sifra_formal/group_E
EXTRACTION_CSV=${RESULT}/group_E_extraction_runs.csv
VERIFIER_CSV=${RESULT}/group_E_verifier_runs.csv
OUT=${RESULT}/figures

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
echo "===== SIFRA formal E6 figures started: $(date) ====="
test -s "${EXTRACTION_CSV}"
test -s "${VERIFIER_CSV}"
"${PYTHON}" -m py_compile scripts/plot_sifra_group_e.py
"${PYTHON}" scripts/plot_sifra_group_e.py \
  --extraction-csv "${EXTRACTION_CSV}" \
  --verifier-csv "${VERIFIER_CSV}" \
  --out-dir "${OUT}"
test -s "${OUT}/figure_E1_encoder_ablation.pdf"
test -s "${OUT}/figure_E2_verifier_calibration.pdf"
echo "===== SIFRA formal E6 figures completed: $(date) ====="
