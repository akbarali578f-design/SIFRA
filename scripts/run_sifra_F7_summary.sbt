#!/bin/bash
#SBATCH --job-name=sifra_F7_sum
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=slurm-sifra-F7-%j.out
#SBATCH --error=slurm-sifra-F7-%j.err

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
RESULT_DIR=${ROOT}/results/sifra_formal/group_F

cd "${ROOT}"
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"
mkdir -p "${RESULT_DIR}" "${ROOT}/logs"

echo "===== SIFRA formal F7 summary started: $(date) ====="
"${PYTHON}" -m py_compile scripts/summarize_sifra_group_f.py
"${PYTHON}" scripts/summarize_sifra_group_f.py --result-root "${RESULT_DIR}"
test -s "${RESULT_DIR}/group_F_runs.csv"
test -s "${RESULT_DIR}/group_F_summary.json"
echo "===== SIFRA formal F7 summary completed: $(date) ====="
