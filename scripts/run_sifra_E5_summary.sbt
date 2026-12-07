#!/bin/bash
#SBATCH --job-name=sifra_E5_sum
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-E5-summary-%j.out
#SBATCH --error=slurm-sifra-E5-summary-%j.err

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
cd "${ROOT}"
export PYTHONPATH="${ROOT}:${ROOT}/scripts:${PYTHONPATH:-}"

"${PYTHON}" -m py_compile scripts/summarize_sifra_group_e.py
"${PYTHON}" scripts/summarize_sifra_group_e.py \
  --group-a-root "${ROOT}/models/sifra_formal/group_A" \
  --group-e-root "${ROOT}/models/sifra_formal/group_E" \
  --result-root "${ROOT}/results/sifra_formal/group_E"

test -s "${ROOT}/results/sifra_formal/group_E/group_E_extraction_runs.csv"
test -s "${ROOT}/results/sifra_formal/group_E/group_E_verifier_runs.csv"
test -s "${ROOT}/results/sifra_formal/group_E/group_E_summary.json"
echo "===== SIFRA formal E5 summary completed: $(date) ====="
