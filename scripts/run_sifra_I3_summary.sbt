#!/bin/bash
#SBATCH --job-name=sifra_I3_sum
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-sifra-I3-%j.out
#SBATCH --error=slurm-sifra-I3-%j.err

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
echo "===== SIFRA formal I3 summary started: $(date) ====="
"${PYTHON}" scripts/summarize_sifra_group_i.py \
  --run-root "${ROOT}/models/sifra_formal/group_I" \
  --result-root "${ROOT}/results/sifra_formal/group_I"
echo "===== SIFRA formal I3 summary completed: $(date) ====="
