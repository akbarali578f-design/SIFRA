#!/bin/bash
#SBATCH --job-name=sifra_B5_sum
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-B5-summary-%j.out
#SBATCH --error=slurm-sifra-B5-summary-%j.err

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
export PYTHONPATH="${ROOT}:${PYTHONPATH:-}"

"${PYTHON}" -m py_compile \
  scripts/summarize_sifra_group_a.py \
  scripts/summarize_sifra_group_b.py
"${PYTHON}" scripts/summarize_sifra_group_b.py \
  --group-a-root "${ROOT}/models/sifra_formal/group_A" \
  --group-b-root "${ROOT}/models/sifra_formal/group_B" \
  --out-dir "${ROOT}/results/sifra_formal/group_B"

test -s "${ROOT}/results/sifra_formal/group_B/group_B_runs.csv"
test -s "${ROOT}/results/sifra_formal/group_B/group_B_summary.json"
echo "===== SIFRA formal B5 summary completed: $(date) ====="
