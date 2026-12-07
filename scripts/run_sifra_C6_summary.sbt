#!/bin/bash
#SBATCH --job-name=sifra_C6_sum
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-C6-summary-%j.out
#SBATCH --error=slurm-sifra-C6-summary-%j.err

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
  scripts/summarize_sifra_group_c.py
"${PYTHON}" scripts/summarize_sifra_group_c.py \
  --group-a-root "${ROOT}/models/sifra_formal/group_A" \
  --group-c-root "${ROOT}/models/sifra_formal/group_C" \
  --out-dir "${ROOT}/results/sifra_formal/group_C"

test -s "${ROOT}/results/sifra_formal/group_C/group_C_runs.csv"
test -s "${ROOT}/results/sifra_formal/group_C/group_C_summary.json"
echo "===== SIFRA formal C6 summary completed: $(date) ====="
